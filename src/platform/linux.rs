// Copyright (c) NVIDIA CORPORATION
// SPDX-License-Identifier: Apache-2.0

use super::NvSwitchGeneration;
use crate::nvlink::ManagementFunction;
use crate::{attr_hex, attr_id, context, normalize_bdf, nvlink, Sysfs};
use std::{fs, io};

/// A VGA or 3D controller function of any vendor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuFunction {
    pub bdf: String,
    pub vendor: u32,
}

/// A network controller function is any function of PCI base class 0x02,
/// whatever its vendor, Ethernet or InfiniBand, PF or VF.  The class is the
/// only filter because which of them a guest wants is its own decision, just
/// as `gpus` leaves the vendor to `gpus_by_vendor`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetworkFunction {
    pub bdf: String,
    pub vendor: u32,
}

/// An NVSwitch that is a PCI function of its own. [`super::is_nvswitch`]
/// accepts it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchFunction {
    pub bdf: String,
    /// The PCI device ID the scan read. A consumer can report an ID in
    /// neither driver list without a second read of sysfs.
    pub device: u16,
}

impl SwitchFunction {
    /// `None` for a device ID in neither driver list. Such a function stays
    /// in the topology. Vendor and class decide what belongs to the fabric.
    pub fn generation(&self) -> Option<NvSwitchGeneration> {
        NvSwitchGeneration::from_device_id(self.device)
    }
}

/// Lists are sorted by canonical BDF so boot-time selection is deterministic.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Topology {
    /// Every vendor, so classification can tell a mixed or unknown platform from
    /// an NVIDIA one. Include pre-CC GPUs so init policy does not depend on CC
    /// support.
    pub gpus: Vec<GpuFunction>,
    /// Vendor and bridge class identify a switch. The device ID read in the
    /// same scan names its generation. Neither needs BAR access.
    pub switches: Vec<SwitchFunction>,
    /// Include sibling PFs because full-capability PFs may lack the VPD marker.
    pub management_functions: Vec<ManagementFunction>,
    /// Every network controller, the management PFs among them, in BDF order.
    /// That is the order a guest's CDI spec indexes them in.  The list is here
    /// so an init that already has the topology does not scan PCI a second
    /// time for them.
    pub network_functions: Vec<NetworkFunction>,
}

impl Topology {
    /// The GPUs of one vendor, or every vendor's for `None`. An NVIDIA init
    /// passes `Some(nvlink::NVIDIA)`: another vendor's display device must
    /// neither load the NVIDIA driver nor make a lone GPU look linked.
    pub fn gpus_by_vendor(&self, vendor: Option<u32>) -> impl Iterator<Item = &GpuFunction> {
        self.gpus
            .iter()
            .filter(move |gpu| vendor.is_none() || vendor == Some(gpu.vendor))
    }

    pub fn fabric_interface(&self) -> crate::platform::FabricInterface {
        crate::platform::FabricInterface::from_presence(
            !self.switches.is_empty(),
            !self.management_functions.is_empty(),
        )
    }

    /// The generation all direct NVSwitches have, from the device IDs the
    /// scan read. Fabric Manager settings differ by generation. Its user
    /// guide calls `ABORT_CUDA_JOBS_ON_FM_EXIT` "not effective on DGX H100
    /// and NVIDIA HGX H100 and later NVSwitch-based systems". `None` when
    /// there is no direct switch, when a device ID is in neither driver
    /// list, or when the switches are of different generations.
    /// [`Topology::switches`] holds the device IDs that tell the three
    /// apart.
    pub fn switch_generation(&self) -> Option<NvSwitchGeneration> {
        let mut generations = self.switches.iter().map(SwitchFunction::generation);
        let first = generations.next()??;
        generations
            .all(|generation| generation == Some(first))
            .then_some(first)
    }

    /// The node's NVSwitch fabric as PCI functions, switches then management
    /// functions: what Shared NVSwitch mode passes through or manages as one
    /// unit (NVIDIA HGX integration guide, release 19.0, §3.2.2).  On HGX
    /// H100/H200 the switch chips are bridge functions; on HGX B200/B300 the
    /// NVSwitches "are represented as full and limited capability PFs under
    /// the management Mellanox ConnectX" (§3.2.2.2), so those PFs are the
    /// fabric.  One definition for the host side that passes it through and
    /// the guest side that receives it.
    pub fn fabric(&self) -> impl Iterator<Item = &str> {
        self.switches
            .iter()
            .map(|switch| switch.bdf.as_str())
            .chain(self.management_functions.iter().map(|f| f.bdf.as_str()))
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct DetectedPlatform {
    pub topology: Topology,
    pub platform: crate::platform::Platform,
}

/// Keep family evidence beside the management interface when GPUs are absent.
pub fn discover(sysfs: &Sysfs) -> io::Result<DetectedPlatform> {
    discover_with_catalog(sysfs, crate::catalog::Catalog::builtin())
}

pub fn discover_with_catalog(
    sysfs: &Sysfs,
    catalog: crate::catalog::Catalog<'_>,
) -> io::Result<DetectedPlatform> {
    let topology = discover_topology(sysfs)?;
    let gpus = topology
        .gpus
        .iter()
        .map(|gpu| {
            let path = sysfs.devices().join(&gpu.bdf);
            Ok(crate::platform::GpuIdentity::new(
                attr_id(&path, "vendor")?,
                attr_id(&path, "device")?,
                attr_id(&path, "subsystem_vendor")?,
                attr_id(&path, "subsystem_device")?,
            ))
        })
        .collect::<io::Result<Vec<_>>>()?;
    let platform =
        crate::platform::classify_with_catalog(gpus, topology.fabric_interface(), catalog);
    Ok(DetectedPlatform { topology, platform })
}

pub(crate) struct PciFunction {
    pub bdf: String,
    pub vendor: u32,
    pub class: u32,
}

pub(crate) fn pci_functions(sysfs: &Sysfs) -> io::Result<Vec<PciFunction>> {
    let root = sysfs.devices();
    let entries = fs::read_dir(&root).map_err(|e| context(e, root.display()))?;
    let mut functions = Vec::new();
    for entry in entries {
        let entry = entry?;
        let Some(bdf) = entry.file_name().to_str().and_then(normalize_bdf) else {
            continue;
        };
        let path = root.join(&bdf);
        let vendor = attr_hex(&path, "vendor")?;
        functions.push(PciFunction {
            bdf,
            vendor,
            class: attr_hex(&path, "class")?,
        });
    }
    functions.sort_by(|a, b| a.bdf.cmp(&b.bdf));
    Ok(functions)
}

/// A VGA or 3D controller function of one vendor, or of any vendor for `None`.
fn is_gpu(function: &PciFunction, vendor: Option<u32>) -> bool {
    (vendor.is_none() || vendor == Some(function.vendor)) && super::is_gpu_class(function.class)
}

/// Init needs GPU BDFs before loading drivers, without BAR or VPD access.
/// `None` lists every vendor's GPUs; `Some(nvlink::NVIDIA)` only those that
/// take the NVIDIA driver. Identity errors propagate so a failed scan cannot
/// select CPU-only mode.
pub fn discover_gpus(sysfs: &Sysfs, vendor: Option<u32>) -> io::Result<Vec<String>> {
    Ok(pci_functions(sysfs)?
        .into_iter()
        .filter(|function| is_gpu(function, vendor))
        .map(|device| device.bdf)
        .collect())
}

/// PCI inventory exists independently of NVLink switches or RDMA drivers.
/// VPD may require root; errors propagate to avoid selecting the wrong startup mode.
pub fn discover_topology(sysfs: &Sysfs) -> io::Result<Topology> {
    let functions = pci_functions(sysfs)?;
    let gpus = functions
        .iter()
        .filter(|function| is_gpu(function, None))
        .map(|function| GpuFunction {
            bdf: function.bdf.clone(),
            vendor: function.vendor,
        })
        .collect();
    let network_functions = functions
        .iter()
        .filter(|function| super::is_network_class(function.class))
        .map(|function| NetworkFunction {
            bdf: function.bdf.clone(),
            vendor: function.vendor,
        })
        .collect();
    let (switches, management_functions) = nvlink::discover_fabric(sysfs, &functions)?;
    Ok(Topology {
        gpus,
        switches,
        management_functions,
        network_functions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nvlink::NVIDIA;
    use crate::testfs;

    #[test]
    fn network_functions_are_every_vendors_class_02_function_in_bdf_order() {
        let fake = testfs::fake();
        fake.add_connectx("0000:05:00.0", true);
        fake.add_pci_device("0000:03:00.0", 0x8086, 0x1572, 0x020000, None);
        fake.add_pci_device("0000:04:00.0", 0x15b3, 0x1021, 0x060400, None);
        let topology = discover_topology(&fake.sysfs).unwrap();
        assert_eq!(
            topology.network_functions,
            vec![
                NetworkFunction {
                    bdf: "0000:03:00.0".to_owned(),
                    vendor: 0x8086,
                },
                NetworkFunction {
                    bdf: "0000:05:00.0".to_owned(),
                    vendor: 0x15b3,
                },
            ]
        );
    }

    #[test]
    fn platform_preserves_the_service_vm_interface_without_gpus() {
        let fake = testfs::fake();
        fake.add_connectx("0000:05:00.0", true);
        let detected = discover(&fake.sysfs).unwrap();
        assert_eq!(detected.platform.kind, crate::platform::Kind::Unknown);
        assert_eq!(
            detected.platform.fabric,
            crate::platform::FabricInterface::ConnectX
        );
        assert_eq!(detected.platform.gpu_count, 0);
        assert_eq!(detected.topology.management_functions.len(), 1);
        assert_eq!(
            detected.topology.fabric().collect::<Vec<_>>(),
            ["0000:05:00.0"]
        );
    }

    #[test]
    fn fabric_is_the_switch_chips_then_the_management_pfs() {
        let topology = Topology {
            gpus: Vec::new(),
            switches: ["0000:03:00.0", "0000:04:00.0"]
                .map(|bdf| SwitchFunction {
                    bdf: bdf.to_owned(),
                    device: testfs::H100_NVSWITCH,
                })
                .into(),
            management_functions: vec![ManagementFunction {
                bdf: "0000:05:00.0".to_owned(),
                sw_mng: true,
            }],
            network_functions: Vec::new(),
        };
        assert_eq!(
            topology.fabric().collect::<Vec<_>>(),
            ["0000:03:00.0", "0000:04:00.0", "0000:05:00.0"]
        );
        assert_eq!(Topology::default().fabric().count(), 0);
    }

    #[test]
    fn subsystem_identity_refines_the_managed_fabric_family() {
        let fake = testfs::fake();
        fake.add_connectx("0000:05:00.0", true);
        let bdf = "0000:40:00.0";
        fake.add_pci_device(bdf, 0x10de, 0x3002, 0x030200, None);
        fs::write(fake.device(bdf).join("subsystem_device"), "0x2277").unwrap();
        assert_eq!(
            discover(&fake.sysfs).unwrap().platform.kind,
            crate::platform::Kind::HgxRx00
        );
        fs::write(fake.device(bdf).join("device"), "0x2941").unwrap();
        fs::write(fake.device(bdf).join("subsystem_device"), "0x2046").unwrap();
        assert_eq!(
            discover(&fake.sysfs).unwrap().platform.kind,
            crate::platform::Kind::Coherent(crate::gpu::Family::Blackwell)
        );
    }

    #[test]
    fn missing_or_invalid_gpu_subsystem_identity_is_an_error() {
        let fake = testfs::fake();
        let bdf = "0000:40:00.0";
        fake.add_pci_device(bdf, 0x10de, 0x3002, 0x030200, None);
        fs::remove_file(fake.device(bdf).join("subsystem_device")).unwrap();
        assert!(discover(&fake.sysfs).is_err());
        for value in ["not hex", "0x10000"] {
            fs::write(fake.device(bdf).join("subsystem_device"), value).unwrap();
            assert!(discover(&fake.sysfs).is_err());
        }
        fs::write(fake.device(bdf).join("subsystem_device"), "0x2277").unwrap();
        fs::write(fake.device(bdf).join("device"), "0x10000").unwrap();
        assert!(discover(&fake.sysfs).is_err());
    }

    #[test]
    fn pcie_only_gpu_needs_neither_switches_nor_an_rdma_tree() {
        let fake = testfs::fake();
        fake.add_pci_device("0000:01:00.0", 0x10de, 0x2331, 0x030200, None);
        fs::write(
            fake.device("0000:01:00.0").join("subsystem_device"),
            "0x1626",
        )
        .unwrap();
        let detected = discover(&fake.sysfs).unwrap();
        assert_eq!(
            detected.platform.kind,
            crate::platform::Kind::Pcie(crate::gpu::Family::Hopper)
        );
        assert_eq!(
            detected.platform.fabric,
            crate::platform::FabricInterface::None
        );
        assert_eq!(
            detected.topology.gpus,
            [GpuFunction {
                bdf: "0000:01:00.0".to_owned(),
                vendor: 0x10de
            }]
        );
        assert!(detected.topology.switches.is_empty());
        assert!(detected.topology.management_functions.is_empty());
        assert!(!fake.sysfs.infiniband().exists());
    }

    #[test]
    fn non_nvidia_pcie_system_has_no_nvidia_fabric() {
        let fake = testfs::fake();
        fake.add_pci_device("0000:01:00.0", 0x8086, 0x1234, 0x020000, None);
        let detected = discover(&fake.sysfs).unwrap();
        assert_eq!(detected.platform.gpu_count, 0);
        assert_eq!(
            detected.platform.fabric,
            crate::platform::FabricInterface::None
        );
        assert_eq!(detected.platform.kind, crate::platform::Kind::Unknown);
    }

    #[test]
    fn gpu_inventory_keeps_other_vendors_without_applying_nvidia_profiles() {
        let fake = testfs::fake();
        let vga = "0000:01:00.0";
        fake.add_pci_device(vga, 0x1002, 0x2330, 0x030000, None);
        fs::write(fake.device(vga).join("subsystem_device"), "0x16c0").unwrap();
        assert_eq!(discover_gpus(&fake.sysfs, None).unwrap(), [vga]);
        let detected = discover(&fake.sysfs).unwrap();
        assert_eq!(detected.platform.gpu_count, 1);
        assert_eq!(detected.platform.kind, crate::platform::Kind::Unknown);
        // The inventory keeps it; the NVIDIA filter does not see it.
        assert_eq!(detected.topology.gpus.len(), 1);
        assert_eq!(detected.topology.gpus_by_vendor(None).count(), 1);
        assert_eq!(detected.topology.gpus_by_vendor(Some(NVIDIA)).count(), 0);
        assert!(discover_gpus(&fake.sysfs, Some(NVIDIA)).unwrap().is_empty());

        // Beside an NVIDIA GPU the platform stays unknown, but init sees one GPU.
        let gpu = "0000:02:00.0";
        fake.add_pci_device(gpu, 0x10de, 0x2331, 0x030200, None);
        fs::write(fake.device(gpu).join("subsystem_device"), "0x1626").unwrap();
        assert_eq!(discover_gpus(&fake.sysfs, None).unwrap(), [vga, gpu]);
        assert_eq!(discover_gpus(&fake.sysfs, Some(NVIDIA)).unwrap(), [gpu]);
        let detected = discover(&fake.sysfs).unwrap();
        assert_eq!(detected.platform.gpu_count, 2);
        assert_eq!(detected.platform.kind, crate::platform::Kind::Unknown);
        assert_eq!(detected.topology.gpus_by_vendor(None).count(), 2);
        assert_eq!(
            detected
                .topology
                .gpus_by_vendor(Some(NVIDIA))
                .map(|gpu| gpu.bdf.as_str())
                .collect::<Vec<_>>(),
            [gpu]
        );
    }
    #[test]
    fn loaded_extensions_reach_sysfs_discovery_without_changing_defaults() {
        let fake = testfs::fake();
        fake.add_connectx("0000:05:00.0", true);
        let bdf = "0000:40:00.0";
        fake.add_pci_device(bdf, 0x10de, 0xffff, 0x030200, None);
        fs::write(fake.device(bdf).join("subsystem_device"), "0x1234").unwrap();
        let path = fake.root().join("gpus.catalog");
        fs::write(&path, "10de ffff * 1234 gpu GR100 sxm\n").unwrap();
        let file = crate::catalog::CatalogFile::read(fake.root()).unwrap();
        assert_eq!(
            discover_with_catalog(&fake.sysfs, file.catalog())
                .unwrap()
                .platform
                .kind,
            crate::platform::Kind::HgxRx00
        );
        assert_eq!(
            discover(&fake.sysfs).unwrap().platform.kind,
            crate::platform::Kind::Unknown
        );
        fs::write(fake.device(bdf).join("subsystem_device"), "0x1235").unwrap();
        assert_eq!(
            discover_with_catalog(&fake.sysfs, file.catalog())
                .unwrap()
                .platform
                .kind,
            crate::platform::Kind::Unknown
        );
    }
}

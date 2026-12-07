// Copyright (c) Kata Containers contributors
// Copyright (c) NVIDIA CORPORATION
//
// SPDX-License-Identifier: Apache-2.0

//! Fake kernel trees for tests, in a temp directory.
//!
//! Behind the `testfs` feature so a consumer can build the same fixtures its
//! dependency's own tests use, for dev-dependencies only: this writes fake
//! sysfs trees and belongs nowhere near production code.

use std::fs;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use tempfile::TempDir;

use crate::pcie::{EXT_CAP_ACS, EXT_CAP_ATS};
use crate::platform::{vendor, CLASS_BRIDGE_OTHER};
use crate::{normalize_bdf, Sysfs};

/// A sysfs tree, kept alive by the handle: dropping it removes the tree.
pub struct Fake {
    pub sysfs: Sysfs,
    root: TempDir,
}

/// The directories the kernel always has, so a test only has to add what it
/// is about.
pub fn fake() -> Fake {
    let root = tempfile::tempdir().unwrap();
    let sysfs = Sysfs::new(root.path());

    fs::create_dir_all(sysfs.devices()).unwrap();
    fs::create_dir_all(sysfs.bus_pci().join("drivers")).unwrap();
    fs::create_dir_all(sysfs.iommu_groups()).unwrap();
    fs::write(sysfs.drivers_probe(), "").unwrap();

    Fake { sysfs, root }
}

impl Fake {
    pub fn root(&self) -> &Path {
        self.root.path()
    }

    pub fn device(&self, address: &str) -> PathBuf {
        self.sysfs.device(address).expect("a PCI address")
    }

    pub fn add_device(&self, address: &str, driver: Option<&str>) {
        let path = self.device(address);
        fs::create_dir_all(&path).unwrap();
        if !path.join("driver_override").exists() {
            fs::write(path.join("driver_override"), "").unwrap();
        }

        // The kernel links both ways, and names the device by its canonical
        // address on both sides.
        if let Some(driver) = driver {
            let name = path.file_name().expect("a device directory");
            let driver_dir = self.add_driver(driver);
            std::os::unix::fs::symlink(&driver_dir, path.join("driver")).unwrap();
            std::os::unix::fs::symlink(&path, driver_dir.join(name)).unwrap();
        }
    }

    pub fn add_pci_device(
        &self,
        address: &str,
        vendor: u16,
        device: u16,
        class: u32,
        driver: Option<&str>,
    ) {
        self.add_device(address, driver);
        pci_function(&self.sysfs, address, vendor, device, class);
    }

    /// Adds a function below a bridge, nested the way the kernel nests
    /// devices.  The real directory sits under the bridge's and the
    /// `bus/pci/devices` entry is a link to it, so the path says who hangs
    /// off whom.
    pub fn add_pci_device_under(
        &self,
        parent: &str,
        address: &str,
        vendor: u16,
        device: u16,
        class: u32,
    ) {
        let parent = fs::canonicalize(self.device(parent)).expect("an added parent");
        let address = normalize_bdf(address).expect("a PCI address");
        let real = parent.join(&address);
        fs::create_dir_all(&real).unwrap();
        std::os::unix::fs::symlink(&real, self.device(&address)).unwrap();
        self.add_pci_device(&address, vendor, device, class, None);
    }

    /// Makes `vf` an SR-IOV virtual function of `pf` with the `physfn` link
    /// the kernel puts in a virtual function's directory. `vf` must have
    /// been added. `pf` need not exist.
    pub fn set_physfn(&self, vf: &str, pf: &str) {
        std::os::unix::fs::symlink(self.device(pf), self.device(vf).join("physfn")).unwrap();
    }

    /// Writes a configuration space whose extended capability list is
    /// `caps`, each `(id, registers after the header)` chained in order from
    /// 0x100 and padded to a dword, as the specification lays them out.  The
    /// space is the full 4 KiB, since [`crate::pcie`] takes the length as the
    /// sign of a PCI Express function.  The conventional 256 bytes stay zero
    /// because the capability walk never reads them.
    pub fn set_ext_capabilities(&self, address: &str, caps: &[(u16, &[u8])]) {
        let mut config = vec![0u8; 4096];
        let mut offset = 0x100usize;
        for (i, (id, body)) in caps.iter().enumerate() {
            let len = (4 + body.len()).div_ceil(4) * 4;
            let next = if i + 1 < caps.len() { offset + len } else { 0 };
            let header = u32::from(*id) | (1 << 16) | ((next as u32) << 20);
            config[offset..offset + 4].copy_from_slice(&header.to_le_bytes());
            config[offset + 4..offset + 4 + body.len()].copy_from_slice(body);
            offset += len;
        }
        fs::write(self.device(address).join("config"), config).unwrap();
    }

    /// Makes ACS the one extended capability of the function, with these
    /// capability and control registers. The call replaces the whole list.
    /// The capability is at 0x100.
    pub fn set_acs(&self, address: &str, cap: u16, ctrl: u16) {
        self.set_ext_capabilities(address, &[(EXT_CAP_ACS, &registers(cap, ctrl))]);
    }

    /// Makes ATS the one extended capability of the function, with a zero
    /// capability register and this control register. The call replaces the
    /// whole list.
    pub fn set_ats(&self, address: &str, ctrl: u16) {
        self.set_ext_capabilities(address, &[(EXT_CAP_ATS, &registers(0, ctrl))]);
    }

    /// Adds the tree of [`switch_path`]. The upstream ports, the NIC and the
    /// GPU get a 4 KiB configuration space without an extended capability.
    /// The root port and each downstream port get one 8-byte capability
    /// before ACS.
    pub fn add_switch_path(&self) {
        use switch_path::{
            DOWNSTREAM_PORTS, GPU, GPU_ID, KERNEL_ACS_CTRL, NIC, NIC_ID, PORT_ACS_CAP, PORT_ID,
            ROOT_PORT, UPSTREAM_PORTS,
        };
        /// Advanced Error Reporting.
        const EXT_CAP_AER: u16 = 0x0001;
        let [upstream, nested] = UPSTREAM_PORTS;
        let [to_nic, to_switch, to_gpu] = DOWNSTREAM_PORTS;
        let (vendor, device, class) = PORT_ID;

        self.add_pci_device(ROOT_PORT, vendor, device, class, None);
        for (parent, port) in [
            (ROOT_PORT, upstream),
            (upstream, to_nic),
            (upstream, to_switch),
            (to_switch, nested),
            (nested, to_gpu),
        ] {
            self.add_pci_device_under(parent, port, vendor, device, class);
        }
        self.add_pci_device_under(to_nic, NIC, NIC_ID.0, NIC_ID.1, NIC_ID.2);
        self.add_pci_device_under(to_gpu, GPU, GPU_ID.0, GPU_ID.1, GPU_ID.2);

        for function in [upstream, nested, NIC, GPU] {
            self.set_ext_capabilities(function, &[]);
        }
        // A reader that tests only the first entry of the list finds no ACS
        // on these ports.
        let acs = registers(PORT_ACS_CAP, KERNEL_ACS_CTRL);
        for port in [ROOT_PORT, to_nic, to_switch, to_gpu] {
            self.set_ext_capabilities(port, &[(EXT_CAP_AER, &[0u8; 4]), (EXT_CAP_ACS, &acs)]);
        }
    }

    /// Everything [`crate::PciDev`] reads to open a function: identity,
    /// config space, a runtime-PM policy that needs no waking, `reset`, and
    /// a `resource0`.  The BAR0 is sparse, the registers a caller reaches
    /// for being megabytes apart.
    pub fn add_mappable_device(
        &self,
        address: &str,
        vendor: u16,
        device: u16,
        class: u32,
        bar0_len: u64,
    ) {
        self.add_pci_device(address, vendor, device, class, None);

        let path = self.device(address);
        fs::File::create(path.join("resource0"))
            .and_then(|bar0| bar0.set_len(bar0_len))
            .unwrap();
        fs::write(path.join("config"), [0u8; 64]).unwrap();
        fs::write(path.join("reset"), "").unwrap();
        fs::create_dir(path.join("power")).unwrap();
        fs::write(path.join("power/control"), "auto\n").unwrap();
        fs::write(path.join("power/runtime_status"), "active\n").unwrap();
    }

    /// A ConnectX-7 InfiniBand function with the VPD of the management
    /// ConnectX when `sw_mng`, of a data-path NIC otherwise.  Every real
    /// ConnectX has a VPD; a function without the attribute is its own case.
    pub fn add_connectx(&self, address: &str, sw_mng: bool) {
        let (vendor, device, class) = CONNECTX7_IB;
        self.add_pci_device(address, vendor, device, class, None);
        write_va(&self.device(address), sw_mng);
    }

    /// An NVSwitch with the device ID given.  [`A100_NVSWITCH`] and
    /// [`H100_NVSWITCH`] are the IDs pci.ids names.  A test of one
    /// generation needs no ID of its own.
    pub fn add_nvswitch(&self, address: &str, device: u16) {
        let class = CLASS_BRIDGE_OTHER << 8;
        self.add_pci_device(address, vendor::NVIDIA as u16, device, class, None);
    }

    pub fn set_register(&self, address: &str, offset: u64, value: u32) {
        fs::OpenOptions::new()
            .write(true)
            .open(self.device(address).join("resource0"))
            .and_then(|bar0| bar0.write_all_at(&value.to_le_bytes(), offset))
            .unwrap();
    }

    pub fn add_driver(&self, name: &str) -> PathBuf {
        let path = self.driver(name);
        fs::create_dir_all(&path).unwrap();
        if !path.join("unbind").exists() {
            fs::write(path.join("unbind"), "").unwrap();
        }
        path
    }

    pub fn driver(&self, name: &str) -> PathBuf {
        self.sysfs.driver(name).expect("a driver name")
    }

    /// A loaded module, as `/sys/module/<module>/drivers/pci:<driver>`.
    pub fn add_module(&self, module: &str, driver: &str) {
        let path = self
            .sysfs
            .module(module)
            .expect("a module name")
            .join("drivers")
            .join(format!("pci:{driver}"));
        fs::create_dir_all(path).unwrap();
    }

    pub fn add_iommu_group(&self, group: u32) -> PathBuf {
        let path = self.sysfs.iommu_groups().join(group.to_string());
        fs::create_dir_all(&path).unwrap();
        path
    }

    /// Makes both links the kernel makes, the function's `iommu_group` and
    /// the group's `devices/<address>` entry.  A consumer that lists a group's
    /// members reads the second, and wrote it by hand in its own tests while
    /// the fixture made only the first.
    pub fn set_iommu_group(&self, address: &str, group: u32) {
        let path = self.add_iommu_group(group);
        let function = self.device(address);
        std::os::unix::fs::symlink(&path, function.join("iommu_group")).unwrap();
        let devices = path.join("devices");
        fs::create_dir_all(&devices).unwrap();
        // The listing names the function as the kernel spells it, so a lookup
        // by canonical address finds it whatever the caller wrote.
        let name = function.file_name().unwrap().to_owned();
        std::os::unix::fs::symlink(&function, devices.join(name)).unwrap();
    }

    pub fn add_infiniband(&self, name: &str, address: &str, node_type: &str, fw_ver: &str) {
        let path = self.sysfs.infiniband().join(name);
        fs::create_dir_all(&path).unwrap();
        std::os::unix::fs::symlink(self.device(address), path.join("device")).unwrap();
        fs::write(path.join("node_type"), format!("{node_type}\n")).unwrap();
        fs::write(path.join("fw_ver"), format!("{fw_ver}\n")).unwrap();
    }

    /// Adds a `umad<N>` or `issm<N>` entry of `ib_umad` that names its
    /// InfiniBand device in `ibdev`.  That is the one attribute a caller
    /// matching MAD cdevs to a device reads, so it is the one the fixture
    /// writes.
    pub fn add_infiniband_mad(&self, name: &str, ibdev: &str) {
        let path = self.sysfs.infiniband_mad().join(name);
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("ibdev"), format!("{ibdev}\n")).unwrap();
    }

    /// `dev` is the cdev's `<major>:<minor>`, as sysfs prints it.
    pub fn add_infiniband_verbs(&self, name: &str, ibdev: &str, dev: &str) {
        let path = self.sysfs.infiniband_verbs().join(name);
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("ibdev"), format!("{ibdev}\n")).unwrap();
        fs::write(path.join("dev"), format!("{dev}\n")).unwrap();
    }

    pub fn driver_override(&self, address: &str) -> String {
        read(self.device(address).join("driver_override"))
    }

    pub fn drivers_probe(&self) -> String {
        read(self.sysfs.drivers_probe())
    }

    pub fn driver_unbind(&self, driver: &str) -> String {
        read(self.driver(driver).join("unbind"))
    }
}

fn read(path: PathBuf) -> String {
    fs::read_to_string(path).unwrap_or_default()
}

/// The attributes a PCI function carries, written the way sysfs prints them,
/// under `bus/pci/devices/<address>`.  Both fixture families write a function
/// through here, so there is one description of one.
fn pci_function(sysfs: &Sysfs, address: &str, vendor: u16, device: u16, class: u32) -> PathBuf {
    let path = sysfs.device(address).expect("a PCI address");
    fs::create_dir_all(&path).unwrap();
    fs::write(path.join("vendor"), format!("{vendor:#06x}\n")).unwrap();
    fs::write(path.join("subsystem_vendor"), format!("{vendor:#06x}\n")).unwrap();
    // The catalog reads `subsystem_device` with the rest of the identity, and
    // a function without it is an error, so every fixture carries one.  Zero
    // claims no particular board.
    fs::write(path.join("subsystem_device"), "0x0000\n").unwrap();
    fs::write(path.join("device"), format!("{device:#06x}\n")).unwrap();
    fs::write(path.join("class"), format!("{class:#08x}\n")).unwrap();
    fs::write(path.join("numa_node"), "0\n").unwrap();
    path
}

/// The registers after the header of an ACS or an ATS capability. Both have
/// a 16-bit capability register followed by a 16-bit control register.
fn registers(cap: u16, ctrl: u16) -> [u8; 4] {
    let (cap, ctrl) = (cap.to_le_bytes(), ctrl.to_le_bytes());
    [cap[0], cap[1], ctrl[0], ctrl[1]]
}

/// The tree [`Fake::add_switch_path`] adds.
///
/// ```text
/// 14:02.0 (root port, ACS)
/// └── 15:00.0 (upstream)
///     ├── 16:00.0 (downstream, ACS) ── 17:00.0 NIC
///     └── 16:01.0 (downstream, ACS) ── 18:00.0 (upstream)
///                                      └── 19:00.0 (downstream, ACS) ── 1a:00.0 GPU
/// ```
///
/// The PCI Express base specification defines ACS for root ports, switch
/// downstream ports and multi-function devices.
///
/// The addresses, the IDs and the ACS values are fixed. A consumer's tests
/// compare against them.
pub mod switch_path {
    use crate::pcie::{
        ACS_COMPLETION_REDIRECT, ACS_DIRECT_TRANSLATED, ACS_EGRESS_CONTROL, ACS_REQUEST_REDIRECT,
        ACS_SOURCE_VALIDATION, ACS_TRANSLATION_BLOCKING, ACS_UPSTREAM_FORWARDING,
    };

    /// Vendor, device and 24-bit class, in the order
    /// [`super::Fake::add_pci_device`] takes them. Every port of the tree has
    /// `PORT_ID`.
    pub const PORT_ID: (u16, u16, u32) = (0x15b3, 0x197c, 0x060400);
    pub const NIC_ID: (u16, u16, u32) = (0x15b3, 0x1025, 0x020000);
    /// The device ID is in the GH100 range of [`crate::gpu::CHIPS`].
    /// [`crate::gpu::chip_for`] returns that chip.
    pub const GPU_ID: (u16, u16, u32) = (0x10de, 0x2330, 0x030200);

    pub const ROOT_PORT: &str = "0000:14:02.0";
    /// The upstream port of the first switch, then of the second.
    pub const UPSTREAM_PORTS: [&str; 2] = ["0000:15:00.0", "0000:18:00.0"];
    /// The port above the NIC, the port above the second switch, and the port
    /// above the GPU. [`crate::pcie::switch_ports`] returns all three for the
    /// GPU. It returns the first two for the NIC.
    pub const DOWNSTREAM_PORTS: [&str; 3] = ["0000:16:00.0", "0000:16:01.0", "0000:19:00.0"];
    pub const NIC: &str = "0000:17:00.0";
    pub const GPU: &str = "0000:1a:00.0";

    /// A port with ACS advertises every isolation bit and Direct Translated
    /// P2P.
    pub const PORT_ACS_CAP: u16 = ACS_SOURCE_VALIDATION
        | ACS_TRANSLATION_BLOCKING
        | ACS_REQUEST_REDIRECT
        | ACS_COMPLETION_REDIRECT
        | ACS_UPSTREAM_FORWARDING
        | ACS_EGRESS_CONTROL
        | ACS_DIRECT_TRANSLATED;
    /// The bits the kernel enables on such a port at enumeration.
    pub const KERNEL_ACS_CTRL: u16 = ACS_SOURCE_VALIDATION
        | ACS_REQUEST_REDIRECT
        | ACS_COMPLETION_REDIRECT
        | ACS_UPSTREAM_FORWARDING;
}

/// A ConnectX-7 as an InfiniBand controller: vendor, device, 24-bit class.
const CONNECTX7_IB: (u16, u16, u32) = (0x15b3, 0x1021, 0x020700);

/// The LR10 switch of DGX and HGX A100.  pci.ids: `GA100 [A100 NVSwitch]`.
pub const A100_NVSWITCH: u16 = 0x1af1;
/// The LS10 switch of DGX and HGX H100.  pci.ids: `GH100 [H100 NVSwitch]`.
pub const H100_NVSWITCH: u16 = 0x22a3;

/// Add one fake cdev `vfio<n>` with the given PCI `vendor`, `device` and
/// 24-bit `class`.  The function sits alone on bus `n & 0xff` of domain
/// `n >> 8`, so every cdev number below 2^24 gets an address of its own;
/// [`add_at`] places it.
///
/// `root` is both the `/dev/vfio` and the sysfs root: the cdev lands at
/// `<root>/devices/vfio<n>` and its function under `<root>/bus/pci/devices`,
/// so a caller passes `root` and `Sysfs::new(root)` to the same tree.
pub fn add(root: &Path, n: u32, vendor: u16, device: u16, class: u32) {
    let address = format!("{:04x}:{:02x}:00.0", n >> 8, n & 0xff);
    add_at(root, n, &address, vendor, device, class);
}

/// [`add`] at a chosen address, so a test can put several functions on one
/// slot.  Laid out the way the kernel does it: the function under
/// `bus/pci/devices/<address>` carries the identity, and
/// `class/vfio-dev/vfio<n>/device` links to it.  Returns the function's
/// directory, for the attributes a test is about.
pub fn add_at(root: &Path, n: u32, address: &str, vendor: u16, device: u16, class: u32) -> PathBuf {
    let devices = root.join("devices");
    fs::create_dir_all(&devices).unwrap();
    fs::write(devices.join(format!("vfio{n}")), b"").unwrap();
    let sysfs = Sysfs::new(root);
    let function = pci_function(&sysfs, address, vendor, device, class);
    let vfio_dev = sysfs.vfio_dev(&format!("vfio{n}"));
    fs::create_dir_all(&vfio_dev).unwrap();
    // Relative to the link, as the kernel spells it, so the tree reads the
    // same from any working directory when `root` is a relative path.
    let target = Path::new("../../../bus/pci/devices").join(function.file_name().unwrap());
    std::os::unix::fs::symlink(target, vfio_dev.join("device")).unwrap();
    function
}

/// A ConnectX-7 InfiniBand function as cdev `vfio<n>`, with the VPD of the
/// management ConnectX when `sw_mng`, of a data-path NIC otherwise.
/// [`Fake::add_connectx`] adds the PCI function alone; this adds the vfio
/// cdev on top, which is what [`crate::enumerate_iommufd`] sees.
pub fn add_connectx_cdev(root: &Path, n: u32, address: &str, sw_mng: bool) {
    let (vendor, device, class) = CONNECTX7_IB;
    let function = add_at(root, n, address, vendor, device, class);
    write_va(&function, sw_mng);
}

/// The `VA` field NVIDIA's HGX Shared NVSwitch guide (19.0, section 2.5.2.2)
/// shows on the management ConnectX, as `lspci -vv` prints it.
pub const SW_MNG: &[u8] = b"MLX:MN=MLNX:CSKU=V2:UUID=V3:PCI=V0:SMDL=SW_MNG:MODL=C7010Z";

/// The same field on a data-path ConnectX: the vendor fields, no `SMDL` role.
const DATA_PATH: &[u8] = b"MLX:MN=MLNX:CSKU=V2:UUID=V3:PCI=V0";

/// A VPD of one read-only resource holding one keyword, then the end tag.
pub fn vpd(keyword: &[u8; 2], value: &[u8]) -> Vec<u8> {
    let length = (value.len() + 3) as u16;
    let mut data = vec![0x90];
    data.extend(length.to_le_bytes());
    data.extend(keyword);
    data.push(value.len() as u8);
    data.extend(value);
    data.push(0x78);
    data
}

fn write_va(function: &Path, sw_mng: bool) {
    let va = if sw_mng { SW_MNG } else { DATA_PATH };
    fs::write(function.join("vpd"), vpd(b"VA", va)).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A consumer's tests select the NIC by class and the GPU by device ID.
    #[test]
    fn the_switch_path_endpoints_classify_as_a_nic_and_a_known_gpu() {
        use crate::platform::{is_network_class, is_nvidia_gpu};

        let fake = fake();
        fake.add_switch_path();

        let class = |address| crate::attr_hex(&fake.device(address), "class").unwrap();
        assert!(is_network_class(class(switch_path::NIC)));
        let (vendor, device, _) = switch_path::GPU_ID;
        assert!(is_nvidia_gpu(vendor.into(), class(switch_path::GPU)));
        assert_eq!(
            crate::attr_id(&fake.device(switch_path::GPU), "device").unwrap(),
            device
        );
        assert_eq!(crate::gpu::chip_for(device).unwrap().name, "GH100");
    }

    /// The constants are built from the `pcie` bit constants. A swap of two
    /// bit positions there changes these values.
    #[test]
    fn the_switch_path_acs_values_are_the_documented_register_values() {
        assert_eq!(switch_path::PORT_ACS_CAP, 0x007f);
        assert_eq!(switch_path::KERNEL_ACS_CTRL, 0x001d);
    }

    /// A walk that reads ATS opens the configuration space of every endpoint
    /// below a port.
    #[test]
    fn each_endpoint_of_the_switch_path_has_a_configuration_space() {
        let fake = fake();
        fake.add_switch_path();

        for endpoint in [switch_path::NIC, switch_path::GPU] {
            let config = crate::pcie::Config::open(&fake.sysfs, endpoint).unwrap();

            assert_eq!(config.ats().unwrap(), None);
        }
    }

    /// Sysfs spells the device the same on both sides of the link.
    #[test]
    fn links_a_device_by_its_canonical_address() {
        let fake = fake();
        fake.add_device("65:00.0", Some("vfio-pci"));

        let driver = fake.driver("vfio-pci");
        assert!(driver.join("0000:65:00.0").is_symlink());
        assert!(!driver.join("65:00.0").exists());
    }

    /// A consumer's test relies on three facts.  pci.ids names each constant.
    /// Each constant is of the generation its name says.  `add_nvswitch`
    /// writes the class nvidia.ko binds.
    #[test]
    fn the_nvswitch_fixture_ids_classify_as_their_generations() {
        use crate::platform::is_nvswitch;
        use crate::platform::NvSwitchGeneration::{self, Lr10, Ls10};

        let fake = fake();
        for (address, device, generation, name) in [
            ("0000:03:00.0", A100_NVSWITCH, Lr10, "A100 NVSwitch"),
            ("0000:04:00.0", H100_NVSWITCH, Ls10, "H100 NVSwitch"),
        ] {
            let named = crate::pci_ids::Device::from_vid_pid(vendor::NVIDIA as u16, device);
            assert!(named.is_some_and(|named| named.name().contains(name)));
            fake.add_nvswitch(address, device);
            let path = fake.device(address);
            let attr = |name| crate::attr_hex(&path, name).unwrap();
            assert!(is_nvswitch(attr("vendor"), attr("class")));
            assert_eq!(attr("class"), 0x068000);
            assert_eq!(crate::attr_id(&path, "device").unwrap(), device);
            assert_eq!(NvSwitchGeneration::from_device_id(device), Some(generation));
        }
    }

    /// The identity lives on the function; the vfio-dev entry only links to
    /// it, as the kernel lays it out: a relative link, so the tree does not
    /// depend on where `root` was spelled from.
    #[test]
    fn a_cdev_links_to_the_function_that_carries_its_identity() {
        let root = tempfile::tempdir().unwrap();
        add(root.path(), 42, 0x10de, 0x2330, 0x030200);

        let sysfs = Sysfs::new(root.path());
        let device = sysfs.vfio_dev("vfio42").join("device");
        assert_eq!(
            fs::read_link(&device).unwrap(),
            Path::new("../../../bus/pci/devices/0000:2a:00.0")
        );
        assert_eq!(
            fs::canonicalize(&device).unwrap(),
            fs::canonicalize(sysfs.device("0000:2a:00.0").unwrap()).unwrap()
        );
        assert_eq!(read(device.join("vendor")), "0x10de\n");
    }

    /// Cdev numbers are independent of PCI bus numbers, so the fixture must
    /// not run out of addresses at 256.
    #[test]
    fn every_cdev_number_gets_an_address_of_its_own() {
        let root = tempfile::tempdir().unwrap();
        for n in [255, 256, 0x1_00ff] {
            add(root.path(), n, 0x10de, 0x2330, 0x030200);
        }

        let devs = crate::enumerate_iommufd(root.path(), &Sysfs::new(root.path()));
        assert_eq!(
            devs.iter().map(|dev| dev.bdf.as_str()).collect::<Vec<_>>(),
            ["0000:ff:00.0", "0001:00:00.0", "0100:ff:00.0"]
        );
    }

    /// Both fixture families describe the management ConnectX the same
    /// way, so the cdevs one enumerates are the functions a topology scan
    /// names.
    #[test]
    fn a_connectx_cdev_is_the_function_the_scan_names() {
        let root = tempfile::tempdir().unwrap();
        add_connectx_cdev(root.path(), 1, "0000:05:00.0", true);
        add_connectx_cdev(root.path(), 2, "0000:05:00.1", false);

        let sysfs = Sysfs::new(root.path());
        let cdevs = crate::enumerate_iommufd(root.path(), &sysfs);
        let topology = crate::nvlink::discover(&sysfs).unwrap();
        assert_eq!(
            cdevs.iter().map(|dev| dev.bdf.as_str()).collect::<Vec<_>>(),
            topology
                .management_functions
                .iter()
                .map(|function| function.bdf.as_str())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            topology
                .management_functions
                .iter()
                .map(|function| function.sw_mng)
                .collect::<Vec<_>>(),
            [true, false]
        );
    }

    #[test]
    fn an_iommu_group_lists_its_member_by_canonical_address() {
        let f = fake();
        f.add_pci_device("65:00.0", 0x10de, 0x2330, 0x030200, None);
        f.set_iommu_group("65:00.0", 7);
        assert!(f
            .sysfs
            .iommu_groups()
            .join("7/devices/0000:65:00.0")
            .is_symlink());
        assert!(f.device("0000:65:00.0").join("iommu_group").is_symlink());
    }
}

// Copyright (c) NVIDIA CORPORATION
// SPDX-License-Identifier: Apache-2.0

//! NVIDIA accelerator platform classification, independent of the system OEM.
//! HGX variants describe hardware profiles shared by HGX-based OEM/DGX systems;
//! PCI evidence cannot establish an exact chassis model or NVL72 rack membership.
//! The classifier uses neither an allocator nor firmware/driver access.

#[cfg(feature = "std")]
pub(crate) mod linux;
mod nvswitch;
#[cfg(feature = "std")]
pub use linux::{
    discover, discover_gpus, discover_topology, discover_with_catalog, DetectedPlatform,
    GpuFunction, NetworkFunction, SwitchFunction, Topology,
};
pub use nvswitch::NvSwitchGeneration;

use crate::catalog::Catalog;
use crate::gpu::{Attachment, Family};

pub mod vendor {
    pub const NVIDIA: u32 = 0x10de;
    pub const MELLANOX: u32 = 0x15b3;
}

pub const CLASS_VGA_CONTROLLER: u32 = 0x0300;
pub const CLASS_3D_CONTROLLER: u32 = 0x0302;
pub const CLASS_BRIDGE_OTHER: u32 = 0x0680;

pub const fn is_gpu_class(class: u32) -> bool {
    matches!(class >> 8, CLASS_VGA_CONTROLLER | CLASS_3D_CONTROLLER)
}

/// PCI base class 0x02, network controller. The `CLASS_*` constants above
/// hold base class and subclass. Those compare with `class >> 8`. This one
/// compares with `class >> 16`. It is private to keep it out of a
/// `class >> 8` comparison.
const BASE_CLASS_NETWORK: u32 = 0x02;

/// A network controller of any subclass, Ethernet or InfiniBand. `class` is
/// the 24-bit class code of the sysfs `class` attribute.
pub const fn is_network_class(class: u32) -> bool {
    class >> 16 == BASE_CLASS_NETWORK
}

pub const fn is_nvidia_gpu(vendor: u32, class: u32) -> bool {
    vendor == self::vendor::NVIDIA && is_gpu_class(class)
}

/// The vendor and class nvidia.ko binds as an NVSwitch (`nvswitch_pci_table`
/// in open-gpu-kernel-modules `kernel-open/nvidia/linux_nvswitch.c`). The
/// driver also requires programming interface 0 and a device ID in its lists.
/// This predicate tests neither. nvidia.ko does not bind a function without
/// both. The topology still reports a direct NVSwitch fabric for it.
pub const fn is_nvswitch(vendor: u32, class: u32) -> bool {
    vendor == self::vendor::NVIDIA && class >> 8 == CLASS_BRIDGE_OTHER
}

/// [`is_nvidia_gpu`] on the raw sysfs `vendor` and `class` attribute strings
/// (`"0x10de"`, `"0x030200"`), so callers holding them need no parsing of
/// their own. A value that is not a hex ID is not an NVIDIA GPU.
pub fn is_nvidia_gpu_sysfs(vendor: &str, class: &str) -> bool {
    match (crate::parse_hex_id(vendor), crate::parse_hex_id(class)) {
        (Some(vendor), Some(class)) => is_nvidia_gpu(vendor, class),
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Unknown,
    Pcie(Family),
    HgxHx00,
    HgxBx00,
    HgxRx00,
    Coherent(Family),
    Mixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FabricInterface {
    None,
    DirectNvSwitch,
    ConnectX,
    Mixed,
}

impl FabricInterface {
    pub const fn from_presence(direct_switches: bool, management_pfs: bool) -> Self {
        match (direct_switches, management_pfs) {
            (false, false) => Self::None,
            (true, false) => Self::DirectNvSwitch,
            (false, true) => Self::ConnectX,
            (true, true) => Self::Mixed,
        }
    }
}

/// Full PCI identity of a VGA/3D function. Unsupported GPU profiles stay unknown.
pub type GpuIdentity = crate::catalog::PciIdentity;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Platform {
    pub kind: Kind,
    pub fabric: FabricInterface,
    pub gpu_count: usize,
}

/// A missing/unknown GPU identity cannot prove Bx00 versus Rx00 in a ServiceVM.
/// Partial assignments need no fixed GPU or management-PF count.
pub fn classify(gpus: impl IntoIterator<Item = GpuIdentity>, fabric: FabricInterface) -> Platform {
    classify_with_catalog(gpus, fabric, Catalog::builtin())
}

pub fn classify_with_catalog(
    gpus: impl IntoIterator<Item = GpuIdentity>,
    fabric: FabricInterface,
    catalog: Catalog<'_>,
) -> Platform {
    let mut first = None;
    let mut unknown = false;
    let mut mixed = false;
    let mut gpu_count = 0;
    for gpu in gpus {
        gpu_count += 1;
        let Some(properties) = catalog
            .lookup(gpu)
            .and_then(|record| crate::gpu::properties(gpu.vendor, gpu.device, record))
        else {
            unknown = true;
            continue;
        };
        let identity = (properties.chip.family, properties.attachment);
        match first {
            None => first = Some(identity),
            Some(previous) => mixed |= previous != identity,
        }
    }
    let kind = if mixed || fabric == FabricInterface::Mixed {
        Kind::Mixed
    } else if unknown {
        Kind::Unknown
    } else {
        match (first, fabric) {
            (Some((family, Attachment::Coherent)), _) => Kind::Coherent(family),
            (Some((family, Attachment::Pcie)), _) => Kind::Pcie(family),
            (Some((Family::Hopper, Attachment::Sxm)), FabricInterface::DirectNvSwitch) => {
                Kind::HgxHx00
            }
            (Some((Family::Blackwell, Attachment::Sxm)), FabricInterface::ConnectX) => {
                Kind::HgxBx00
            }
            (Some((Family::Rubin, Attachment::Sxm)), FabricInterface::ConnectX) => Kind::HgxRx00,
            _ => Kind::Unknown,
        }
    };
    Platform {
        kind,
        fabric,
        gpu_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(device: u16, subsystem_device: u16) -> GpuIdentity {
        let nvidia = vendor::NVIDIA as u16;
        GpuIdentity::new(nvidia, device, nvidia, subsystem_device)
    }

    #[test]
    fn nvidia_gpu_classification() {
        const GPU_3D: u32 = CLASS_3D_CONTROLLER << 8;
        const GPU_VGA: u32 = CLASS_VGA_CONTROLLER << 8;
        const OTHER_DISPLAY: u32 = 0x038000;
        const NVSWITCH: u32 = 0x068000;
        const GPU_AUDIO: u32 = 0x040300;
        const ETHERNET: u32 = 0x020000;
        const AMD: u32 = 0x1002;

        for (vendor, class, expected) in [
            (vendor::NVIDIA, GPU_3D, true),
            (vendor::NVIDIA, GPU_VGA, true),
            (vendor::NVIDIA, OTHER_DISPLAY, false),
            (vendor::NVIDIA, NVSWITCH, false),
            (vendor::NVIDIA, GPU_AUDIO, false),
            (vendor::MELLANOX, ETHERNET, false),
            (AMD, GPU_VGA, false),
        ] {
            assert_eq!(
                is_nvidia_gpu(vendor, class),
                expected,
                "{vendor:#x} {class:#08x}"
            );
        }
        assert!(is_gpu_class(GPU_VGA));
        assert!(!is_gpu_class(NVSWITCH));
    }

    #[test]
    fn an_nvswitch_is_an_nvidia_other_bridge_function() {
        const NVSWITCH: u32 = 0x068000;
        const NVSWITCH_WITH_A_PROGRAMMING_INTERFACE: u32 = NVSWITCH | 0x01;
        const PCI_BRIDGE: u32 = 0x060400;
        const HOST_BRIDGE: u32 = 0x060000;
        const GPU_3D: u32 = CLASS_3D_CONTROLLER << 8;
        const USB_CONTROLLER: u32 = 0x0c0330;
        const AMD: u32 = 0x1002;

        for (vendor, class, expected) in [
            (vendor::NVIDIA, NVSWITCH, true),
            (vendor::NVIDIA, NVSWITCH_WITH_A_PROGRAMMING_INTERFACE, true),
            (vendor::NVIDIA, PCI_BRIDGE, false),
            (vendor::NVIDIA, HOST_BRIDGE, false),
            (vendor::NVIDIA, GPU_3D, false),
            (vendor::NVIDIA, USB_CONTROLLER, false),
            (vendor::MELLANOX, NVSWITCH, false),
            (AMD, NVSWITCH, false),
        ] {
            assert_eq!(
                is_nvswitch(vendor, class),
                expected,
                "{vendor:#x} {class:#08x}"
            );
        }
    }

    #[test]
    fn a_network_controller_is_known_by_its_base_class() {
        const ETHERNET: u32 = 0x020000;
        const INFINIBAND: u32 = 0x020700;
        const NVME: u32 = 0x010802;
        const PCI_BRIDGE: u32 = 0x060400;
        // The subclass byte 0x02 equals the network base class.
        const GPU_3D: u32 = CLASS_3D_CONTROLLER << 8;

        assert!(is_network_class(ETHERNET));
        assert!(is_network_class(INFINIBAND));
        assert!(!is_network_class(NVME));
        assert!(!is_network_class(PCI_BRIDGE));
        assert!(!is_network_class(GPU_3D));
    }

    #[test]
    fn sysfs_attribute_strings_classify_without_their_own_parsing() {
        const NVIDIA: &str = "0x10de";
        const NVIDIA_AS_SYSFS_PRINTS_IT: &str = "0x10DE\n";
        const MELLANOX: &str = "0x15b3";
        const AMD: &str = "0x1002";
        const GPU_3D: &str = "0x030200";
        const GPU_VGA: &str = "0x030000";
        const NVSWITCH: &str = "0x068000";
        const ETHERNET: &str = "0x020000";
        const NOT_AN_ID: &str = "nvidia";

        for (vendor, class, expected) in [
            (NVIDIA, GPU_3D, true),
            (NVIDIA_AS_SYSFS_PRINTS_IT, GPU_VGA, true),
            (NVIDIA, NVSWITCH, false),
            (MELLANOX, ETHERNET, false),
            (AMD, GPU_VGA, false),
            ("", GPU_3D, false),
            (NVIDIA, "", false),
            (NOT_AN_ID, GPU_3D, false),
        ] {
            assert_eq!(
                is_nvidia_gpu_sysfs(vendor, class),
                expected,
                "{vendor:?} {class:?}"
            );
        }
    }

    #[test]
    fn hgx_profiles_require_matching_gpu_attachment_and_interface() {
        for (identity, fabric, expected) in [
            (
                gpu(0x2330, 0x16c0),
                FabricInterface::DirectNvSwitch,
                Kind::HgxHx00,
            ),
            (
                gpu(0x2335, 0x18be),
                FabricInterface::DirectNvSwitch,
                Kind::HgxHx00,
            ),
            (
                gpu(0x2901, 0x1999),
                FabricInterface::ConnectX,
                Kind::HgxBx00,
            ),
            (
                gpu(0x3182, 0x20e5),
                FabricInterface::ConnectX,
                Kind::HgxBx00,
            ),
            (
                gpu(0x3002, 0x2277),
                FabricInterface::ConnectX,
                Kind::HgxRx00,
            ),
        ] {
            for count in [1, 4, 8] {
                assert_eq!(
                    classify(core::iter::repeat_n(identity, count), fabric),
                    Platform {
                        kind: expected,
                        fabric,
                        gpu_count: count
                    }
                );
            }
        }
    }

    #[test]
    fn coherent_attachment_preserves_the_fabric_interface() {
        for (identity, family) in [
            (gpu(0x2342, 0x16eb), Family::Hopper),
            (gpu(0x2941, 0x2046), Family::Blackwell),
            (gpu(0x3041, 0x221a), Family::Rubin),
            (gpu(0x307e, 0x221a), Family::Rubin),
            (gpu(0x30ff, 0x221b), Family::Rubin),
        ] {
            for fabric in [FabricInterface::None, FabricInterface::ConnectX] {
                let platform = classify([identity], fabric);
                assert_eq!(platform.kind, Kind::Coherent(family));
                assert_eq!(platform.fabric, fabric);
            }
        }
    }

    #[test]
    fn unknown_parts_do_not_prove_an_hgx_platform() {
        for identities in [[gpu(0xffff, 0xffff)], [gpu(0x2901, 0xffff)]] {
            assert_eq!(
                classify(identities, FabricInterface::DirectNvSwitch).kind,
                Kind::Unknown
            );
        }
        assert_eq!(
            classify([gpu(0x2901, 0x1999)], FabricInterface::None).kind,
            Kind::Unknown
        );
        assert_eq!(
            classify([gpu(0x2330, 0x16c0)], FabricInterface::ConnectX).kind,
            Kind::Unknown
        );
        for identities in [
            [gpu(0xffff, 0), gpu(0x2901, 0x1999)],
            [gpu(0x2901, 0x1999), gpu(0xffff, 0)],
        ] {
            assert_eq!(
                classify(identities, FabricInterface::ConnectX).kind,
                Kind::Unknown
            );
        }
    }

    #[test]
    fn pcie_attachment_does_not_imply_a_switched_fabric() {
        for (identity, family) in [
            (gpu(0x2331, 0x1626), Family::Hopper),
            (gpu(0x2924, 0x18b6), Family::Blackwell),
        ] {
            for fabric in [
                FabricInterface::None,
                FabricInterface::DirectNvSwitch,
                FabricInterface::ConnectX,
            ] {
                let platform = classify([identity], fabric);
                assert_eq!(platform.kind, Kind::Pcie(family));
                assert_eq!(platform.fabric, fabric);
            }
        }
    }

    #[test]
    fn management_only_assignment_keeps_the_family_unknown() {
        for fabric in [
            FabricInterface::None,
            FabricInterface::DirectNvSwitch,
            FabricInterface::ConnectX,
        ] {
            assert_eq!(
                classify([], fabric),
                Platform {
                    kind: Kind::Unknown,
                    fabric,
                    gpu_count: 0
                }
            );
        }
    }

    #[test]
    fn mixed_families_attachments_and_interfaces_are_explicit() {
        assert_eq!(
            classify(
                [gpu(0x2330, 0x16c0), gpu(0x2901, 0x1999)],
                FabricInterface::ConnectX
            )
            .kind,
            Kind::Mixed
        );
        assert_eq!(
            classify(
                [gpu(0x29bc, 0x1985), gpu(0x29bc, 0x2045)],
                FabricInterface::ConnectX
            )
            .kind,
            Kind::Mixed
        );
        assert_eq!(classify([], FabricInterface::Mixed).kind, Kind::Mixed);
    }

    #[test]
    fn interface_depends_on_presence() {
        assert_eq!(
            FabricInterface::from_presence(false, false),
            FabricInterface::None
        );
        assert_eq!(
            FabricInterface::from_presence(true, false),
            FabricInterface::DirectNvSwitch
        );
        assert_eq!(
            FabricInterface::from_presence(false, true),
            FabricInterface::ConnectX
        );
        assert_eq!(
            FabricInterface::from_presence(true, true),
            FabricInterface::Mixed
        );
    }

    #[test]
    fn another_vendors_device_id_cannot_become_an_nvidia_platform() {
        let identity = GpuIdentity::new(0x1002, 0x2330, 0x10de, 0x16c0);
        let platform = classify([identity], FabricInterface::DirectNvSwitch);
        assert_eq!(platform.kind, Kind::Unknown);
        assert_eq!(platform.gpu_count, 1);
    }

    #[test]
    fn extension_classifies_new_devices_and_keeps_builtins() {
        let catalog = Catalog::parse("10de ffff * * gpu GR100 sxm\n").unwrap();
        assert_eq!(
            classify_with_catalog([gpu(0xffff, 0)], FabricInterface::ConnectX, catalog).kind,
            Kind::HgxRx00
        );
        assert_eq!(
            classify([gpu(0xffff, 0)], FabricInterface::ConnectX).kind,
            Kind::Unknown
        );
        assert_eq!(
            classify_with_catalog(
                [gpu(0x2330, 0x16c0)],
                FabricInterface::DirectNvSwitch,
                catalog
            )
            .kind,
            Kind::HgxHx00
        );
        assert_eq!(
            classify_with_catalog([gpu(0xfffe, 0)], FabricInterface::ConnectX, catalog).kind,
            Kind::Unknown
        );
    }
}

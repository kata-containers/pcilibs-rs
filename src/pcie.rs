// Copyright (c) 2026 Kata Containers contributors
//
// SPDX-License-Identifier: Apache-2.0

//! PCI Express configuration space and switch topology, for the
//! peer-to-peer path between a passthrough device and its neighbours.
//!
//! The kernel computes IOMMU groups from the ACS isolation bits at
//! enumeration and, with an IOMMU on, sets those bits itself on every port
//! that has them.  What it leaves alone is Direct Translated P2P, the ACS
//! bit that lets a request a NIC has already translated through ATS cross a
//! switch to a GPU without a round trip through the root complex (NVIDIA
//! HGX Shared NVSwitch guide 19.0, sections 2.6 and 2.7).  Both capabilities
//! are read and written here through the function's `config` file.  A
//! write, and any read past the first 64 bytes, needs root.

use std::fs::{self, OpenOptions};
use std::io;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

use crate::{attr_hex, attr_id, context, failed, normalize_bdf, Sysfs};

/// The extended capability IDs come from section 7.6.2 of the PCI Express
/// base specification.
pub const EXT_CAP_ACS: u16 = 0x000d;
pub const EXT_CAP_ATS: u16 = 0x000f;

/// The extended capability list starts right above conventional config
/// space and the whole space is 4 KiB.
const EXT_CAP_START: u64 = 0x100;
const EXT_CONFIG_LEN: u64 = 4096;

/// The ACS registers sit at these offsets from the capability, per section
/// 7.7.11.
pub const ACS_CAP: u64 = 0x4;
pub const ACS_CTRL: u64 = 0x6;
pub const ACS_SOURCE_VALIDATION: u16 = 1 << 0;
pub const ACS_TRANSLATION_BLOCKING: u16 = 1 << 1;
pub const ACS_REQUEST_REDIRECT: u16 = 1 << 2;
pub const ACS_COMPLETION_REDIRECT: u16 = 1 << 3;
pub const ACS_UPSTREAM_FORWARDING: u16 = 1 << 4;
pub const ACS_EGRESS_CONTROL: u16 = 1 << 5;
pub const ACS_DIRECT_TRANSLATED: u16 = 1 << 6;
/// Capability bits 0 to 6 name the seven ACS functions above.  Each has its
/// enable bit at the same position of the control register.  Capability bit 7
/// is ACS Enhanced Capability.  It covers the controls in control bits 7 to
/// 12.  Capability bits 15:8 hold the Egress Control Vector Size.
const ACS_FUNCTIONS: u16 = 0x007f;

/// The ATS control register sits at this offset from the capability, per
/// section 10.5.1.3.
pub const ATS_CTRL: u64 = 0x6;
pub const ATS_ENABLE: u16 = 1 << 15;

/// A PCI-to-PCI bridge is a root port or a switch's upstream or downstream
/// port.
const CLASS_PCI_BRIDGE: u32 = 0x0604;

/// A function's configuration space is reached through its sysfs `config`
/// file rather than a mapped bus.  The kernel serialises a user's accesses
/// with its own, and the file is there for every function the bus lists.
#[derive(Debug)]
pub struct Config {
    address: String,
    path: PathBuf,
}

/// The ACS registers as one read returned them.  A caller turns on only a
/// bit that `cap` has.  `ctrl` is the value at that read.
/// [`Config::enable_acs`] reads the register again before it writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Acs {
    pub cap: u16,
    pub ctrl: u16,
}

impl Acs {
    /// Whether the function implements every ACS function in `bits`.
    /// `supports` returns `false` for a `bits` value with a bit above 6.
    /// Such a bit names no ACS function.
    pub fn supports(&self, bits: u16) -> bool {
        self.cap & ACS_FUNCTIONS & bits == bits
    }

    pub fn enabled(&self, bits: u16) -> bool {
        self.ctrl & bits == bits
    }
}

/// Whether [`Config::enable_acs`] wrote the control register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Enabled {
    /// Every requested bit was on.  Nothing was written.
    Already,
    /// The register was written with the requested bits added.
    Now,
}

/// An ATS capability is read and never written.  A device's firmware decides
/// whether it is there at all, and the IOMMU driver sets the enable bit when
/// it attaches the device to a domain.  A caller only learns whether the
/// device's requests arrive translated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ats {
    pub offset: u64,
    pub ctrl: u16,
}

impl Ats {
    pub fn enabled(&self) -> bool {
        self.ctrl & ATS_ENABLE != 0
    }
}

impl Config {
    pub fn open(sysfs: &Sysfs, address: &str) -> io::Result<Self> {
        let dir = sysfs.device(address).ok_or_else(|| {
            failed(
                io::ErrorKind::InvalidInput,
                format!("{address:?} is not a PCI address"),
            )
        })?;
        let path = dir.join("config");
        if !path.is_file() {
            return Err(failed(
                io::ErrorKind::NotFound,
                format!(
                    "no PCI device {address} under {}",
                    sysfs.devices().display()
                ),
            ));
        }
        let address = dir
            .file_name()
            .expect("a device directory")
            .to_string_lossy()
            .into_owned();

        Ok(Self { address, path })
    }

    pub fn address(&self) -> &str {
        &self.address
    }

    fn read(&self, offset: u64, bytes: &mut [u8]) -> io::Result<()> {
        OpenOptions::new()
            .read(true)
            .open(&self.path)
            .and_then(|file| file.read_exact_at(bytes, offset))
            .map_err(|err| {
                context(
                    err,
                    format!(
                        "{}: read config space at {offset:#x} (past 64 bytes needs root)",
                        self.address
                    ),
                )
            })
    }

    pub fn read16(&self, offset: u64) -> io::Result<u16> {
        let mut bytes = [0u8; 2];
        self.read(offset, &mut bytes)?;
        Ok(u16::from_le_bytes(bytes))
    }

    pub fn read32(&self, offset: u64) -> io::Result<u32> {
        let mut bytes = [0u8; 4];
        self.read(offset, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    pub fn write16(&self, offset: u64, value: u16) -> io::Result<()> {
        OpenOptions::new()
            .write(true)
            .open(&self.path)
            .and_then(|file| file.write_all_at(&value.to_le_bytes(), offset))
            .map_err(|err| {
                context(
                    err,
                    format!(
                        "{}: write config space at {offset:#x} (needs root)",
                        self.address
                    ),
                )
            })
    }

    /// A conventional PCI function's `config` is 256 bytes and has no list
    /// above it.  Sysfs sizes a PCI Express function's at 4 KiB whoever reads
    /// it.
    fn has_extended_space(&self) -> io::Result<bool> {
        let len = fs::metadata(&self.path)
            .map_err(|err| context(err, format!("{}: stat config space", self.address)))?
            .len();
        Ok(len >= EXT_CONFIG_LEN)
    }

    /// Returns the offset of extended capability `id`, or `None` when the
    /// function does not have it.
    pub fn ext_capability(&self, id: u16) -> io::Result<Option<u64>> {
        if !self.has_extended_space()? {
            return Ok(None);
        }

        let mut offset = EXT_CAP_START;
        // A well-formed list visits each dword at most once.
        for _ in 0..(EXT_CONFIG_LEN - EXT_CAP_START) / 4 {
            let header = self.read32(offset)?;
            // No list at all reads as zero, and a function answering nothing
            // reads as all ones.
            if header == 0 || header == u32::MAX {
                return Ok(None);
            }
            if header as u16 == id {
                return Ok(Some(offset));
            }
            let next = u64::from(header >> 20) & !0x3;
            if next < EXT_CAP_START {
                return Ok(None);
            }
            offset = next;
        }

        Err(failed(
            io::ErrorKind::InvalidData,
            format!(
                "{}: the extended capability list does not terminate",
                self.address
            ),
        ))
    }

    pub fn acs(&self) -> io::Result<Option<Acs>> {
        self.ext_capability(EXT_CAP_ACS)?
            .map(|offset| self.acs_at(offset))
            .transpose()
    }

    fn acs_at(&self, offset: u64) -> io::Result<Acs> {
        Ok(Acs {
            cap: self.read16(offset + ACS_CAP)?,
            ctrl: self.read16(offset + ACS_CTRL)?,
        })
    }

    /// Turns `bits` on in the ACS control register.  The call reads the
    /// register and writes that value with `bits` added.  The write clears
    /// none of the bits the call read.  With an IOMMU on, the kernel sets
    /// Source Validation, Request Redirect, Completion Redirect and Upstream
    /// Forwarding on every port that has them.
    ///
    /// The read and the write are two accesses.  A bit that the kernel or
    /// another process sets between them is lost.  No lock of this process
    /// excludes those writers.
    ///
    /// The call returns [`io::ErrorKind::InvalidInput`] for a bit above 6.
    /// It returns [`io::ErrorKind::Unsupported`] for a function without the
    /// capability.  It returns the same kind for a bit the capability lacks.
    /// Nothing is written in these cases.  The port hardwires the control
    /// bit of a function it lacks to zero.  It drops a write of such a bit
    /// without an error.
    ///
    /// On every `pci_restore_state` the kernel reads this register from the
    /// port and writes it back.  The kernel clears a bit in that write only
    /// for a `pci=config_acs=` or `pci=disable_acs_redir=` parameter that
    /// matches the port.  Otherwise a bit set here stays on while the port
    /// keeps its registers.  A reset that clears the registers clears the
    /// bit.  A port whose No_Soft_Reset bit is clear loses its registers on
    /// the change from D3hot to D0.  Runtime power management makes that
    /// change on an idle port without a reset request.
    pub fn enable_acs(&self, bits: u16) -> io::Result<Enabled> {
        if bits & !ACS_FUNCTIONS != 0 {
            return Err(failed(
                io::ErrorKind::InvalidInput,
                format!(
                    "{}: {:#06x} names no ACS function",
                    self.address,
                    bits & !ACS_FUNCTIONS
                ),
            ));
        }
        let unsupported = |what: String| {
            failed(
                io::ErrorKind::Unsupported,
                format!("{}: {what}", self.address),
            )
        };
        let offset = self
            .ext_capability(EXT_CAP_ACS)?
            .ok_or_else(|| unsupported("no ACS capability".to_owned()))?;
        let acs = self.acs_at(offset)?;
        if !acs.supports(bits) {
            return Err(unsupported(format!(
                "ACS capability {:#06x} lacks {:#06x}",
                acs.cap,
                bits & !acs.cap
            )));
        }
        if acs.enabled(bits) {
            return Ok(Enabled::Already);
        }

        self.write16(offset + ACS_CTRL, acs.ctrl | bits)?;
        Ok(Enabled::Now)
    }

    pub fn ats(&self) -> io::Result<Option<Ats>> {
        let Some(offset) = self.ext_capability(EXT_CAP_ATS)? else {
            return Ok(None);
        };

        Ok(Some(Ats {
            offset,
            ctrl: self.read16(offset + ATS_CTRL)?,
        }))
    }
}

/// The kernel nests a function's directory under its bridge's, and
/// `bus/pci/devices` links to it.  The real path says who hangs off whom.
fn canonical(sysfs: &Sysfs, address: &str) -> io::Result<PathBuf> {
    let dir = sysfs.device(address).ok_or_else(|| {
        failed(
            io::ErrorKind::InvalidInput,
            format!("{address:?} is not a PCI address"),
        )
    })?;
    fs::canonicalize(&dir).map_err(|err| context(err, format!("resolve {}", dir.display())))
}

/// Returns the bridge a function hangs off.  A root port gets `None`,
/// because its parent is the host bridge, which the bus does not list as a
/// function.
pub fn parent(sysfs: &Sysfs, address: &str) -> io::Result<Option<String>> {
    let real = canonical(sysfs, address)?;

    Ok(real
        .parent()
        .and_then(|dir| dir.file_name())
        .and_then(|name| normalize_bdf(&name.to_string_lossy())))
}

/// Returns the functions directly below a bridge.  They are sorted because
/// `read_dir` returns them in no order a caller can rely on.
pub fn children(sysfs: &Sysfs, address: &str) -> io::Result<Vec<String>> {
    let real = canonical(sysfs, address)?;
    let entries =
        fs::read_dir(&real).map_err(|err| context(err, format!("list {}", real.display())))?;

    let mut children = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|err| context(err, format!("list {}", real.display())))?;
        if let Some(bdf) = normalize_bdf(&entry.file_name().to_string_lossy()) {
            children.push(bdf);
        }
    }
    children.sort();

    Ok(children)
}

/// Whether the function is a PCI-to-PCI bridge: a root port or a switch
/// port.  An address sysfs does not list is an error.  A class that cannot
/// be read is an error.  A walk that read either as "not a bridge" would
/// drop a port and every function below it without a report.
pub fn is_bridge(sysfs: &Sysfs, address: &str) -> io::Result<bool> {
    let dir = sysfs.device(address).ok_or_else(|| {
        failed(
            io::ErrorKind::InvalidInput,
            format!("{address:?} is not a PCI address"),
        )
    })?;

    Ok(attr_hex(&dir, "class")? >> 8 == CLASS_PCI_BRIDGE)
}

/// A switch port with ACS, as [`switch_ports`] read it.  The port is a
/// downstream port, or an upstream port that is a function of a
/// multi-function device.
///
/// Two downstream ports of one switch can have the same vendor and device
/// ID.  A match on one port needs the address too.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwitchPort {
    /// The address as [`normalize_bdf`] spells it.
    pub address: String,
    pub vendor: u16,
    pub device: u16,
    /// The ACS registers at the time of the walk.  The capability register is
    /// read-only.  The kernel writes the control register again on every
    /// `pci_restore_state`.  A caller that checks it later reads it again
    /// with [`Config::acs`].
    pub acs: Acs,
}

/// Returns the ACS-capable ports of every switch between a function and the
/// root.  A peer-to-peer request to or from the function enters and leaves
/// each switch at those ports.  A port with Direct Translated P2P on routes
/// a translated request to the peer port of its switch.  A port with the bit
/// off and Request Redirect on redirects the request upstream towards the
/// root complex.  A root port is not a switch port.  It is left out.  The
/// ports are sorted by address.  The call fails when the `vendor` or `device`
/// attribute of an ACS-capable port cannot be read.  Reading ACS needs root.
pub fn switch_ports(sysfs: &Sysfs, address: &str) -> io::Result<Vec<SwitchPort>> {
    let mut current = normalize_bdf(address).ok_or_else(|| {
        failed(
            io::ErrorKind::InvalidInput,
            format!("{address:?} is not a PCI address"),
        )
    })?;

    let mut ports = Vec::new();
    while let Some(up) = parent(sysfs, &current)? {
        // The bridges below a bridge are switch ports.  The walk keeps the
        // ones with ACS.  It does not read the port type.  The PCI Express
        // base specification defines ACS for a Switch Downstream Port in
        // section 6.12.1.1.  It defines ACS for a Switch Upstream Port that
        // is a function of a multi-function device in section 6.12.1.2.  It
        // defines none for a single-function Switch Upstream Port in section
        // 6.12.1.3.
        for sibling in children(sysfs, &up)? {
            if !is_bridge(sysfs, &sibling)? {
                continue;
            }
            let Some(acs) = Config::open(sysfs, &sibling)?.acs()? else {
                continue;
            };
            let dir = sysfs.devices().join(&sibling);
            ports.push(SwitchPort {
                vendor: attr_id(&dir, "vendor")?,
                device: attr_id(&dir, "device")?,
                address: sibling,
                acs,
            });
        }
        current = up;
    }
    // Each iteration lists the children of a different bridge.  A function
    // has one parent.  No port is pushed twice.
    ports.sort_by(|a, b| a.address.cmp(&b.address));

    Ok(ports)
}

/// Returns what hangs off a port that is not a further switch.  Those are
/// the devices a peer-to-peer request through the port is to or from.
pub fn endpoints(sysfs: &Sysfs, port: &str) -> io::Result<Vec<String>> {
    let mut endpoints = Vec::new();
    for child in children(sysfs, port)? {
        if !is_bridge(sysfs, &child)? {
            endpoints.push(child);
        }
    }

    Ok(endpoints)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testfs::switch_path::{
        DOWNSTREAM_PORTS, GPU, GPU_ID, KERNEL_ACS_CTRL, NIC, PORT_ACS_CAP, PORT_ID, ROOT_PORT,
        UPSTREAM_PORTS,
    };
    use crate::testfs::{self, Fake};
    use rstest::{fixture, rstest};

    /// The tree of [`testfs::switch_path`].
    #[fixture]
    fn switch() -> Fake {
        let fake = testfs::fake();
        fake.add_switch_path();
        fake
    }

    #[rstest]
    #[case::endpoint("0000:1a:00.0", Some("0000:19:00.0"))]
    #[case::downstream_port("0000:16:00.0", Some("0000:15:00.0"))]
    #[case::second_upstream_port("0000:18:00.0", Some("0000:16:01.0"))]
    #[case::port_above_the_gpu("0000:19:00.0", Some("0000:18:00.0"))]
    #[case::root_port("0000:14:02.0", None)]
    fn a_functions_parent_is_the_bridge_it_hangs_off(
        switch: Fake,
        #[case] address: &str,
        #[case] expected: Option<&str>,
    ) {
        assert_eq!(parent(&switch.sysfs, address).unwrap().as_deref(), expected);
    }

    #[rstest]
    fn a_bridges_children_come_in_address_order(switch: Fake) {
        assert_eq!(
            children(&switch.sysfs, "0000:15:00.0").unwrap(),
            ["0000:16:00.0", "0000:16:01.0"]
        );
        assert!(children(&switch.sysfs, "0000:1a:00.0").unwrap().is_empty());
    }

    #[rstest]
    fn a_bridge_is_known_by_its_class(switch: Fake) {
        assert!(is_bridge(&switch.sysfs, "0000:16:00.0").unwrap());
        assert!(!is_bridge(&switch.sysfs, "0000:1a:00.0").unwrap());
    }

    /// A function that is not there is not "not a bridge".
    #[rstest]
    fn a_function_without_a_class_is_not_classified(switch: Fake) {
        assert_eq!(
            is_bridge(&switch.sysfs, "0000:ff:00.0").unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        assert_eq!(
            is_bridge(&switch.sysfs, "not an address")
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        std::fs::remove_file(switch.device(NIC).join("class")).unwrap();
        let err = is_bridge(&switch.sysfs, NIC).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(err.to_string().contains("0000:17:00.0/class"), "{err}");
    }

    /// A port the walk cannot classify is not skipped.  Skipping it would
    /// drop the port and the functions below it from the result.
    #[rstest]
    fn a_port_whose_class_cannot_be_read_fails_the_walk(switch: Fake) {
        std::fs::remove_file(switch.device(DOWNSTREAM_PORTS[0]).join("class")).unwrap();

        let err = switch_ports(&switch.sysfs, GPU).unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(err.to_string().contains("0000:16:00.0/class"), "{err}");
    }

    #[rstest]
    fn an_endpoint_whose_class_cannot_be_read_fails_the_listing(switch: Fake) {
        std::fs::remove_file(switch.device(NIC).join("class")).unwrap();

        let err = endpoints(&switch.sysfs, DOWNSTREAM_PORTS[0]).unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(err.to_string().contains("0000:17:00.0/class"), "{err}");
    }

    /// The NIC's port is on the GPU's path too, since a request between
    /// them enters the switch there.  The second switch is the GPU's alone.
    #[rstest]
    #[case::gpu(GPU, &DOWNSTREAM_PORTS)]
    #[case::nic(NIC, &DOWNSTREAM_PORTS[..2])]
    fn the_switch_ports_are_the_acs_capable_downstream_ports_on_the_path(
        switch: Fake,
        #[case] address: &str,
        #[case] expected: &[&str],
    ) {
        let (vendor, device, _) = PORT_ID;
        let expected: Vec<SwitchPort> = expected
            .iter()
            .map(|address| SwitchPort {
                address: address.to_string(),
                vendor,
                device,
                acs: Acs {
                    cap: PORT_ACS_CAP,
                    ctrl: KERNEL_ACS_CTRL,
                },
            })
            .collect();

        assert_eq!(switch_ports(&switch.sysfs, address).unwrap(), expected);
    }

    /// A caller tests each port for an ACS function from the registers the
    /// walk read.
    #[rstest]
    fn a_port_is_returned_with_its_own_registers(switch: Fake) {
        let without_direct_translated = PORT_ACS_CAP & !ACS_DIRECT_TRANSLATED;
        switch.set_acs(
            DOWNSTREAM_PORTS[1],
            without_direct_translated,
            KERNEL_ACS_CTRL,
        );

        let ports = switch_ports(&switch.sysfs, GPU).unwrap();

        let capable: Vec<bool> = ports
            .iter()
            .map(|port| port.acs.supports(ACS_DIRECT_TRANSLATED))
            .collect();
        assert_eq!(capable, [true, false, true]);
    }

    /// The IDs are part of what the walk returns.  `SwitchPort` has no value
    /// for an ID that was not read.
    #[rstest]
    #[case::vendor("vendor")]
    #[case::device("device")]
    fn a_port_whose_id_cannot_be_read_fails_the_walk(switch: Fake, #[case] id: &str) {
        std::fs::remove_file(switch.device(DOWNSTREAM_PORTS[0]).join(id)).unwrap();

        let err = switch_ports(&switch.sysfs, GPU).unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        let file = format!("0000:16:00.0/{id}");
        assert!(err.to_string().contains(&file), "{err}");
    }

    /// The walk selects by ACS.  It does not read the port type.
    #[rstest]
    #[case::below_the_root_port(UPSTREAM_PORTS[0])]
    #[case::below_a_downstream_port(UPSTREAM_PORTS[1])]
    fn an_upstream_port_with_acs_is_returned_too(switch: Fake, #[case] upstream: &str) {
        switch.set_acs(upstream, PORT_ACS_CAP, KERNEL_ACS_CTRL);

        let ports = switch_ports(&switch.sysfs, GPU).unwrap();

        let addresses: Vec<&str> = ports.iter().map(|port| port.address.as_str()).collect();
        let mut expected = DOWNSTREAM_PORTS.to_vec();
        expected.push(upstream);
        expected.sort();
        assert_eq!(addresses, expected);
    }

    /// A bridge the walk cannot read is not skipped as a bridge without ACS.
    #[rstest]
    fn a_bridge_without_a_config_file_fails_the_walk(switch: Fake) {
        std::fs::remove_file(switch.device(UPSTREAM_PORTS[1]).join("config")).unwrap();

        let err = switch_ports(&switch.sysfs, GPU).unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(err.to_string().contains(UPSTREAM_PORTS[1]), "{err}");
    }

    /// The root port has ACS.  Its position keeps it out of the list.
    #[rstest]
    fn a_function_on_a_root_port_has_no_switch_ports(switch: Fake) {
        let root = Config::open(&switch.sysfs, ROOT_PORT).unwrap();
        assert!(root.acs().unwrap().is_some());
        let (vendor, device, class) = GPU_ID;
        switch.add_pci_device_under(ROOT_PORT, "0000:1b:00.0", vendor, device, class);

        assert!(switch_ports(&switch.sysfs, "0000:1b:00.0")
            .unwrap()
            .is_empty());
        assert!(switch_ports(&switch.sysfs, ROOT_PORT).unwrap().is_empty());
    }

    #[rstest]
    fn switch_ports_take_either_spelling_of_the_address(switch: Fake) {
        assert_eq!(
            switch_ports(&switch.sysfs, "1a:00.0").unwrap(),
            switch_ports(&switch.sysfs, "0000:1a:00.0").unwrap()
        );
        assert_eq!(
            switch_ports(&switch.sysfs, "nope").unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }

    #[rstest]
    fn endpoints_are_the_functions_below_a_port_that_are_not_bridges(switch: Fake) {
        assert_eq!(
            endpoints(&switch.sysfs, "0000:16:00.0").unwrap(),
            ["0000:17:00.0"]
        );
        assert!(endpoints(&switch.sysfs, "0000:16:01.0").unwrap().is_empty());
    }

    #[rstest]
    fn a_missing_function_cannot_be_walked(switch: Fake) {
        assert_eq!(
            parent(&switch.sysfs, "0000:ff:00.0").unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        assert_eq!(
            children(&switch.sysfs, "nope").unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }

    #[rstest]
    fn acs_is_read_where_the_list_puts_it(switch: Fake) {
        let config = Config::open(&switch.sysfs, "16:00.0").unwrap();

        assert_eq!(config.address(), "0000:16:00.0");
        assert_eq!(
            config.ext_capability(EXT_CAP_ACS).unwrap(),
            Some(0x108),
            "after one 8-byte capability"
        );
        let acs = config.acs().unwrap().unwrap();
        assert!(acs.supports(ACS_DIRECT_TRANSLATED));
        assert!(acs.enabled(KERNEL_ACS_CTRL));
        assert!(!acs.enabled(ACS_DIRECT_TRANSLATED));
    }

    fn acs_ctrl(switch: &Fake, port: &str) -> u16 {
        let config = Config::open(&switch.sysfs, port).unwrap();
        config.acs().unwrap().unwrap().ctrl
    }

    #[rstest]
    fn enable_acs_adds_the_bit_and_keeps_the_kernels(switch: Fake) {
        let [port, other, _] = DOWNSTREAM_PORTS;
        let config = Config::open(&switch.sysfs, port).unwrap();
        let before = config.acs().unwrap().unwrap();

        let outcome = config.enable_acs(ACS_DIRECT_TRANSLATED).unwrap();

        assert_eq!(outcome, Enabled::Now);
        let after = config.acs().unwrap().unwrap();
        assert_eq!(after.cap, before.cap);
        assert_eq!(after.ctrl, KERNEL_ACS_CTRL | ACS_DIRECT_TRANSLATED);
        assert_eq!(acs_ctrl(&switch, other), KERNEL_ACS_CTRL);
    }

    /// Source Validation is on in the fixture.  Direct Translated P2P is off.
    #[rstest]
    fn enable_acs_turns_on_the_bits_that_are_off_when_others_are_on(switch: Fake) {
        let port = DOWNSTREAM_PORTS[0];
        let config = Config::open(&switch.sysfs, port).unwrap();

        let outcome = config
            .enable_acs(ACS_SOURCE_VALIDATION | ACS_DIRECT_TRANSLATED)
            .unwrap();

        assert_eq!(outcome, Enabled::Now);
        assert_eq!(
            acs_ctrl(&switch, port),
            KERNEL_ACS_CTRL | ACS_DIRECT_TRANSLATED
        );
    }

    /// A write of the value the register holds leaves the bytes equal.  The
    /// modification time of the file shows it.
    #[rstest]
    fn enable_acs_writes_nothing_when_the_bits_are_on(switch: Fake) {
        let port = DOWNSTREAM_PORTS[0];
        let config = Config::open(&switch.sysfs, port).unwrap();
        let file = std::fs::File::options()
            .write(true)
            .open(switch.device(port).join("config"))
            .unwrap();
        file.set_modified(std::time::UNIX_EPOCH).unwrap();

        let outcome = config.enable_acs(KERNEL_ACS_CTRL).unwrap();

        assert_eq!(outcome, Enabled::Already);
        assert_eq!(acs_ctrl(&switch, port), KERNEL_ACS_CTRL);
        let modified = file.metadata().unwrap().modified().unwrap();
        assert_eq!(modified, std::time::UNIX_EPOCH);
    }

    /// The call reads the register itself.  A value the caller read earlier
    /// is older than a bit the kernel set since.
    #[rstest]
    fn enable_acs_keeps_a_bit_set_after_the_callers_last_read(switch: Fake) {
        let port = DOWNSTREAM_PORTS[0];
        let config = Config::open(&switch.sysfs, port).unwrap();
        let stale = config.acs().unwrap().unwrap();
        let since = KERNEL_ACS_CTRL | ACS_TRANSLATION_BLOCKING;
        switch.set_acs(port, PORT_ACS_CAP, since);
        assert_eq!(stale.ctrl, KERNEL_ACS_CTRL);

        config.enable_acs(ACS_DIRECT_TRANSLATED).unwrap();

        assert_eq!(acs_ctrl(&switch, port), since | ACS_DIRECT_TRANSLATED);
    }

    /// The port drops a write of a control bit it does not implement.  The
    /// refusal is the only report a caller gets.  The error text has the
    /// capability register as the port returned it.  Its vector size is 3.
    #[rstest]
    fn enable_acs_refuses_a_function_the_capability_lacks(switch: Fake) {
        let port = DOWNSTREAM_PORTS[0];
        let cap = (PORT_ACS_CAP & !ACS_DIRECT_TRANSLATED) | 3 << 8;
        switch.set_acs(port, cap, KERNEL_ACS_CTRL);
        let config = Config::open(&switch.sysfs, port).unwrap();

        let err = config
            .enable_acs(ACS_DIRECT_TRANSLATED | ACS_EGRESS_CONTROL)
            .unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::Unsupported);
        assert_eq!(
            err.to_string(),
            "0000:16:00.0: ACS capability 0x033f lacks 0x0040"
        );
        assert_eq!(acs_ctrl(&switch, port), KERNEL_ACS_CTRL);
    }

    /// A vector size of one sets capability bit 8.  Bit 8 names no ACS
    /// function.  The call refuses the argument on a port whose capability
    /// register has the bit.
    #[rstest]
    fn enable_acs_refuses_a_bit_that_names_no_function(switch: Fake) {
        let port = DOWNSTREAM_PORTS[0];
        switch.set_acs(port, PORT_ACS_CAP | 1 << 8, KERNEL_ACS_CTRL);
        let config = Config::open(&switch.sysfs, port).unwrap();

        let err = config
            .enable_acs(ACS_DIRECT_TRANSLATED | 1 << 8)
            .unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(
            err.to_string(),
            "0000:16:00.0: 0x0100 names no ACS function"
        );
        assert_eq!(acs_ctrl(&switch, port), KERNEL_ACS_CTRL);
    }

    #[rstest]
    fn enable_acs_refuses_a_function_without_the_capability(switch: Fake) {
        let config = Config::open(&switch.sysfs, UPSTREAM_PORTS[0]).unwrap();

        let err = config.enable_acs(ACS_DIRECT_TRANSLATED).unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::Unsupported);
        assert_eq!(err.to_string(), "0000:15:00.0: no ACS capability");
    }

    #[rstest]
    fn enable_acs_returns_the_error_of_a_write_that_fails(switch: Fake) {
        let port = DOWNSTREAM_PORTS[0];
        let config = Config::open(&switch.sysfs, port).unwrap();
        let path = switch.device(port).join("config");
        let mut permissions = std::fs::metadata(&path).unwrap().permissions();
        permissions.set_readonly(true);
        std::fs::set_permissions(&path, permissions).unwrap();
        if std::fs::OpenOptions::new().write(true).open(&path).is_ok() {
            return; // root ignores the mode bits
        }

        let err = config.enable_acs(ACS_DIRECT_TRANSLATED).unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(acs_ctrl(&switch, port), KERNEL_ACS_CTRL);
    }

    /// Control bits 7 to 12 are the ACS Enhanced Capability controls.  The
    /// write keeps them as the register holds them.
    #[rstest]
    fn enable_acs_keeps_the_control_bits_above_6(switch: Fake) {
        const ENHANCED: u16 = 1 << 7 | 1 << 8 | 1 << 12;
        let port = DOWNSTREAM_PORTS[0];
        switch.set_acs(port, PORT_ACS_CAP | 1 << 7, KERNEL_ACS_CTRL | ENHANCED);
        let config = Config::open(&switch.sysfs, port).unwrap();

        config.enable_acs(ACS_DIRECT_TRANSLATED).unwrap();

        assert_eq!(
            acs_ctrl(&switch, port),
            KERNEL_ACS_CTRL | ENHANCED | ACS_DIRECT_TRANSLATED
        );
    }

    /// The mask ends at bit 6.  Capability bit 7 and the vector size in bits
    /// 15:8 name no ACS function.
    #[rstest]
    fn a_capability_bit_above_6_is_not_a_supported_function() {
        let acs = Acs {
            cap: 0xffff,
            ctrl: 0,
        };

        assert!(acs.supports(PORT_ACS_CAP));
        for bit in 7..16 {
            assert!(!acs.supports(1 << bit), "bit {bit}");
            assert!(!acs.supports(ACS_DIRECT_TRANSLATED | 1 << bit), "bit {bit}");
        }
    }

    #[rstest]
    #[case::exposed_and_enabled(ATS_ENABLE, true)]
    #[case::exposed_and_off(0, false)]
    fn ats_is_read_from_the_capability(switch: Fake, #[case] ctrl: u16, #[case] enabled: bool) {
        switch.set_ats(NIC, ctrl);

        let ats = Config::open(&switch.sysfs, "0000:17:00.0")
            .unwrap()
            .ats()
            .unwrap()
            .unwrap();

        assert_eq!(ats.offset, 0x100);
        assert_eq!(ats.enabled(), enabled);
    }

    /// A NIC whose firmware keeps ATS off exposes no capability for it.
    #[rstest]
    fn a_capability_the_function_lacks_is_none(switch: Fake) {
        let port = Config::open(&switch.sysfs, "0000:16:00.0").unwrap();
        assert!(port.ats().unwrap().is_none());

        let nic = Config::open(&switch.sysfs, "0000:17:00.0").unwrap();
        assert!(nic.ats().unwrap().is_none());
        assert!(nic.acs().unwrap().is_none());
    }

    /// A function answering nothing reads as all ones.
    #[rstest]
    fn a_space_that_reads_all_ones_has_no_capabilities(switch: Fake) {
        std::fs::write(switch.device("0000:16:00.0").join("config"), [0xffu8; 4096]).unwrap();

        let config = Config::open(&switch.sysfs, "0000:16:00.0").unwrap();

        assert!(config.acs().unwrap().is_none());
    }

    #[rstest]
    fn a_next_pointer_into_conventional_space_ends_the_list(switch: Fake) {
        let mut config = vec![0u8; 4096];
        let header: u32 = 0x0001 | (1 << 16) | (0x40 << 20);
        config[0x100..0x104].copy_from_slice(&header.to_le_bytes());
        std::fs::write(switch.device("0000:16:00.0").join("config"), config).unwrap();

        assert!(Config::open(&switch.sysfs, "0000:16:00.0")
            .unwrap()
            .acs()
            .unwrap()
            .is_none());
    }

    #[rstest]
    fn a_list_that_loops_is_refused(switch: Fake) {
        let mut config = vec![0u8; 4096];
        let header: u32 = 0x0001 | (1 << 16) | (0x100 << 20);
        config[0x100..0x104].copy_from_slice(&header.to_le_bytes());
        std::fs::write(switch.device("0000:16:00.0").join("config"), config).unwrap();

        let err = Config::open(&switch.sysfs, "0000:16:00.0")
            .unwrap()
            .acs()
            .unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    /// A conventional function has 256 bytes and nothing above them.
    #[rstest]
    fn a_conventional_function_has_no_extended_space(switch: Fake) {
        std::fs::write(switch.device("0000:17:00.0").join("config"), [0u8; 256]).unwrap();

        let config = Config::open(&switch.sysfs, "0000:17:00.0").unwrap();

        assert!(config.ext_capability(EXT_CAP_ATS).unwrap().is_none());
    }

    /// An unprivileged reader gets 64 bytes of a space sysfs still sizes at
    /// 4 KiB, so the error has to say so rather than report no capability.
    #[rstest]
    fn a_read_the_kernel_cuts_short_names_the_privilege() {
        let fake = testfs::fake();
        fake.add_mappable_device("0000:65:00.0", 0x10de, 0x2330, 0x030200, 0x1000);
        let config = Config::open(&fake.sysfs, "0000:65:00.0").unwrap();

        let err = config.read16(EXT_CAP_START).unwrap_err().to_string();

        assert!(err.contains("needs root"), "{err}");
        assert!(err.contains("0000:65:00.0"), "{err}");
    }

    #[rstest]
    fn open_refuses_what_is_not_there(switch: Fake) {
        assert_eq!(
            Config::open(&switch.sysfs, "../etc").unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            Config::open(&switch.sysfs, "0000:ff:00.0")
                .unwrap_err()
                .kind(),
            io::ErrorKind::NotFound
        );
        // This function is added without its config file, as one sysfs only
        // half shows would be.
        let (vendor, device, class) = GPU_ID;
        switch.add_pci_device("0000:1c:00.0", vendor, device, class, None);
        assert_eq!(
            Config::open(&switch.sysfs, "0000:1c:00.0")
                .unwrap_err()
                .kind(),
            io::ErrorKind::NotFound
        );
    }

    #[rstest]
    fn writes_need_a_writable_file(switch: Fake) {
        let config = Config::open(&switch.sysfs, "0000:16:00.0").unwrap();
        let path = switch.device("0000:16:00.0").join("config");
        let mut permissions = std::fs::metadata(&path).unwrap().permissions();
        permissions.set_readonly(true);
        std::fs::set_permissions(&path, permissions).unwrap();
        if std::fs::OpenOptions::new().write(true).open(&path).is_ok() {
            return; // root ignores the mode bits
        }

        let err = config.write16(0x10e, 0x5d).unwrap_err().to_string();

        assert!(err.contains("needs root"), "{err}");
    }
}

// SPDX-FileCopyrightText: Copyright (c) NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.

//! In-band NVIDIA confidential computing control: per-GPU CC, and
//! Protected PCIe across a whole HGX baseboard.
//!
//! Rust port of the CC subset of NVIDIA's gpu-admin-tools: query the
//! current mode, set a new one through FSP PRC knobs, and reset the
//! device so it takes effect.  Talks to the hardware only through
//! sysfs (identity, reset) and a BAR0 mapping (registers) — no driver
//! involved.  The device must be idle: not held by nvidia/vfio while in use.
//!
//! ```no_run
//! use pcilibs_rs::cc::{CcMode, Gpu};
//!
//! fn provision(bdf: &str) -> anyhow::Result<()> {
//!     let gpu = Gpu::open(bdf)?;
//!     if gpu.query_cc_mode()? != CcMode::On {
//!         gpu.set_cc_mode(CcMode::On)?;
//!         gpu.reset()?; // the new mode takes effect on reset
//!     }
//!     Ok(())
//! }
//! ```
//!
//! [`discover`] lists CC-capable GPUs without opening them (no root, no
//! device wake-up); [`Gpu::open`] maps BAR0 and needs root.
//!
//! The register access itself is not NVIDIA-specific and lives in the crate
//! root as [`PciDev`].

pub mod fsp;

use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};

use crate::platform::{is_gpu_class, vendor, NvSwitchGeneration};
use crate::{attr_hex, normalize_bdf, poll, PciDev, Sysfs};
use fsp::FspRpc;

/// The three CC modes (gpu-admin-tools `--set-cc-mode` values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CcMode {
    /// Confidential computing disabled.
    Off,
    /// Full confidential computing.
    On,
    /// CC with the profiling/debugging interfaces left open.
    DevTools,
}

impl std::str::FromStr for CcMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "off" => Ok(Self::Off),
            "on" => Ok(Self::On),
            "devtools" => Ok(Self::DevTools),
            _ => bail!("invalid CC mode {s:?} (expected off, on or devtools)"),
        }
    }
}

impl std::fmt::Display for CcMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Off => "off",
            Self::On => "on",
            Self::DevTools => "devtools",
        })
    }
}

/// Protected PCIe: one mode for a whole HGX baseboard, mutually exclusive
/// with per-GPU CC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PpcieMode {
    Off,
    On,
}

impl std::str::FromStr for PpcieMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "off" => Ok(Self::Off),
            "on" => Ok(Self::On),
            _ => bail!("invalid PPCIE mode {s:?} (expected off or on)"),
        }
    }
}

impl std::fmt::Display for PpcieMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Off => "off",
            Self::On => "on",
        })
    }
}

/// Ordered knob writes for `mode` (gpu-admin-tools `set_ppcie_mode`).
///
/// Knob 34 is cleared unconditionally: upstream gates it on
/// `is_nvswitch() or is_hopper`, and only those two reach here.
/// Switches have no BAR0 decoupler, so theirs is only written back to 0.
fn ppcie_knob_plan(mode: PpcieMode, bar0_decoupler: bool) -> Vec<(u32, u16)> {
    let mut plan = Vec::new();
    if mode == PpcieMode::On {
        for knob in [
            fsp::KNOB_2,
            fsp::KNOB_4,
            fsp::KNOB_CCD,
            fsp::KNOB_CCM,
            fsp::KNOB_34,
        ] {
            plan.push((knob, 0));
        }
    }
    let decoupler = if mode == PpcieMode::On && bar0_decoupler {
        2
    } else {
        0
    };
    plan.push((fsp::KNOB_BAR0_DECOUPLER, decoupler));
    plan.push((fsp::KNOB_PPCIE, u16::from(mode == PpcieMode::On)));
    plan
}

pub use crate::gpu::{chip_for, is_c2c, Chip, CHIPS};

const NV_PMC_BOOT_0: u32 = 0x0;

/// CC state lives in secure scratch, bits 1:0: 0 off, 1 on, 3 devtools.
const CC_STATE_HOPPER: u32 = 0x1182cc;
const CC_STATE_BLACKWELL: u32 = 0x590;
/// PPCIE state is bit 5 of that same Hopper scratch register.
const PPCIE_STATE_HOPPER: u32 = 0x1182cc;
const PPCIE_STATE_HOPPER_BIT: u32 = 0x20;
const PPCIE_STATE_SWITCH: u32 = 0x28c50;
const PPCIE_STATE_SWITCH_BIT: u32 = 0x1;
const BOOT_COMPLETE_OK: u32 = 0xff;

/// A register the device could not fetch reads back with `0xbadf` in its
/// upper half (gpu-admin-tools `_is_read_good`).  Masking one for the mode
/// bits turns it into a plausible answer, so the whole value is checked
/// before any of it is decoded.
fn read_state(pci: &PciDev, reg: u32) -> Result<u32> {
    let value = pci.read32(reg);
    ensure!(
        value >> 16 != 0xbadf,
        "{}: register {reg:#x} reads back {value:#010x}, which is a failed read",
        pci.bdf
    );
    Ok(value)
}

/// PCI addresses of all CC-capable NVIDIA GPUs on the node, sorted.
/// Reads only sysfs identity attributes: no root, no BAR0 mapping, and
/// no wake-up of runtime-suspended devices.
pub fn discover(sysfs: &Sysfs) -> Result<Vec<String>> {
    let mut bdfs = Vec::new();
    for entry in std::fs::read_dir(sysfs.devices()).context("read sysfs PCI tree")? {
        let entry = entry?;
        let Some(bdf) = entry.file_name().to_str().and_then(normalize_bdf) else {
            continue;
        };
        let dir = sysfs.devices().join(&bdf);
        let vendor = attr_hex(&dir, "vendor").unwrap_or(0);
        let device = attr_hex(&dir, "device").unwrap_or(0);
        if vendor == vendor::NVIDIA && chip_for(device as u16).is_some() {
            bdfs.push(bdf);
        }
    }
    bdfs.sort();
    Ok(bdfs)
}

/// One CC-capable NVIDIA GPU.
pub struct Gpu {
    pci: PciDev,
    pub chip: &'static Chip,
    pub c2c: bool,
}

impl Gpu {
    /// Open a GPU by PCI address (`0000:65:00.0`; domain optional).
    pub fn open(bdf: &str) -> Result<Self> {
        Self::open_in(&Sysfs::default(), bdf)
    }

    pub fn open_in(sysfs: &Sysfs, bdf: &str) -> Result<Self> {
        let pci = PciDev::open_in(sysfs, bdf)?;
        ensure!(
            u32::from(pci.vendor) == vendor::NVIDIA,
            "{}: vendor {:#06x} is not NVIDIA",
            pci.bdf,
            pci.vendor
        );
        let chip = chip_for(pci.device).with_context(|| {
            format!(
                "{}: device {:#06x} is not a CC-capable GPU (Hopper, Blackwell or Rubin)",
                pci.bdf, pci.device
            )
        })?;
        let c2c = is_c2c(pci.device);
        Self::finish_open(pci, chip, c2c)
    }

    /// Catalog identities must be validated before BAR access or a runtime-PM wake-up.
    /// New IDs may reuse existing register profiles; new protocols still need code.
    pub fn open_in_with_catalog(
        sysfs: &Sysfs,
        bdf: &str,
        catalog: crate::catalog::Catalog<'_>,
    ) -> Result<Self> {
        let path = sysfs.device(bdf).context("invalid PCI address")?;
        ensure!(
            attr_hex(&path, "vendor")? == vendor::NVIDIA,
            "{bdf}: vendor is not NVIDIA"
        );
        ensure!(
            is_gpu_class(attr_hex(&path, "class")?),
            "{bdf}: PCI function is not a GPU"
        );
        let device =
            u16::try_from(attr_hex(&path, "device")?).context("device ID exceeds 16 bits")?;
        let subsystem = u16::try_from(attr_hex(&path, "subsystem_device")?)
            .context("subsystem device ID exceeds 16 bits")?;
        let subvendor = u16::try_from(attr_hex(&path, "subsystem_vendor")?)
            .context("subsystem vendor ID exceeds 16 bits")?;
        let identity =
            crate::catalog::PciIdentity::new(vendor::NVIDIA as u16, device, subvendor, subsystem);
        let record = catalog
            .lookup(identity)
            .with_context(|| format!("{bdf}: {identity:?} is absent from PCI catalog"))?;
        let properties = crate::gpu::properties(identity.vendor, device, record)
            .with_context(|| format!("{bdf}: unsupported NVIDIA GPU profile {}", record.profile))?;
        let pci = PciDev::open_in(sysfs, bdf)?;
        ensure!(
            u32::from(pci.vendor) == vendor::NVIDIA && pci.device == device,
            "{bdf}: PCI identity changed while opening GPU"
        );
        Self::finish_open(
            pci,
            properties.chip,
            properties.attachment == crate::gpu::Attachment::Coherent,
        )
    }

    fn finish_open(pci: PciDev, chip: &'static Chip, c2c: bool) -> Result<Self> {
        let gpu = Self { pci, chip, c2c };

        gpu.wait_for_bar0()?;
        let boot0 = gpu.pci.read32(NV_PMC_BOOT_0);
        ensure!(boot0 != 0xffff_ffff, "{}: BAR0 not accessible", gpu.bdf());
        ensure!(
            boot0 != 0xbadf_0200 && boot0 != 0xbad0_0200,
            "{}: GPU is in a security-fault state (BOOT_0 = {boot0:#010x})",
            gpu.bdf()
        );
        Ok(gpu)
    }

    /// [`discover`] and open every CC-capable GPU.  Fails on the first GPU
    /// that cannot be opened; open individually for per-GPU error handling.
    pub fn enumerate(sysfs: &Sysfs) -> Result<Vec<Gpu>> {
        discover(sysfs)?
            .iter()
            .map(|bdf| Gpu::open_in(sysfs, bdf))
            .collect()
    }

    pub fn bdf(&self) -> &str {
        &self.pci.bdf
    }

    pub fn devid(&self) -> u16 {
        self.pci.device
    }

    /// Blackwell and Rubin keep a BAR0 firewall up during boot; every register
    /// reads all-ones until the FSP lowers it.
    fn wait_for_bar0(&self) -> Result<()> {
        if self.chip.hopper {
            return Ok(());
        }
        poll("BAR0 firewall", Duration::from_secs(15), || {
            self.pci.read32(NV_PMC_BOOT_0) != 0xffff_ffff
        })?;

        Ok(())
    }

    /// Wait until the FSP reports boot complete (scratch reads 0xff).
    pub fn wait_for_boot(&self) -> Result<()> {
        self.wait_for_bar0()?;
        poll("GPU boot complete", Duration::from_secs(10), || {
            self.pci.read32(self.chip.boot_complete) == BOOT_COMPLETE_OK
        })?;

        Ok(())
    }

    /// The mode the GPU is currently running with.
    pub fn query_cc_mode(&self) -> Result<CcMode> {
        self.wait_for_boot()?;
        let reg = if self.chip.hopper {
            CC_STATE_HOPPER
        } else {
            CC_STATE_BLACKWELL
        };
        match read_state(&self.pci, reg)? & 0x3 {
            0x0 => Ok(CcMode::Off),
            0x1 => Ok(CcMode::On),
            0x3 => Ok(CcMode::DevTools),
            _ => bail!(
                "{}: invalid CC state (devtools without CC); fix by setting a CC mode",
                self.bdf()
            ),
        }
    }

    /// Persist a new CC mode in the FSP.  It takes effect on the next GPU
    /// reset — call [`Gpu::reset`] afterwards.
    pub fn set_cc_mode(&self, mode: CcMode) -> Result<()> {
        if self.c2c && !self.chip.c2c_cc_supported && mode != CcMode::Off {
            bail!(
                "{}: enabling CC in-band is not supported on Hopper/Blackwell C2C systems",
                self.bdf()
            );
        }
        // FSP RPC may come up before the boot-complete scratch; if it never
        // does, the RPC polls below fail with a clear error.
        let _ = self.wait_for_boot();

        let rpc = if self.chip.hopper {
            FspRpc::emem(&self.pci)?
        } else {
            FspRpc::mnoc(&self.pci)
        };

        let (ccm, ccd, bar0_decoupler) = match mode {
            CcMode::On => (1, 0, 2),
            CcMode::DevTools => (1, 1, 0),
            CcMode::Off => (0, 0, 0),
        };

        if self.chip.hopper {
            if ccm == 1 {
                // Knobs that conflict with CC are cleared first.
                for knob in [fsp::KNOB_2, fsp::KNOB_4, fsp::KNOB_34] {
                    rpc.knob_check_and_write(knob, 0)?;
                }
                match rpc.knob_read(fsp::KNOB_PPCIE) {
                    Ok(0) => {}
                    Ok(_) => rpc.knob_write(fsp::KNOB_PPCIE, 0)?,
                    // Older firmware without the PPCIE knob.
                    Err(err) if fsp::is_invalid_knob(&err) => {}
                    Err(err) => return Err(err),
                }
            }
            rpc.knob_check_and_write(fsp::KNOB_BAR0_DECOUPLER, bar0_decoupler)?;
        }

        // CCM goes on first and off last so a CCD-only state (invalid)
        // never exists.
        if ccm == 1 {
            rpc.knob_check_and_write(fsp::KNOB_CCM, ccm)?;
            rpc.knob_check_and_write(fsp::KNOB_CCD, ccd)?;
        } else {
            rpc.knob_check_and_write(fsp::KNOB_CCD, ccd)?;
            rpc.knob_check_and_write(fsp::KNOB_CCM, ccm)?;
        }
        Ok(())
    }

    /// Hopper only, not Hopper-plus: Blackwell encrypts NVLink and reports
    /// no PPCIE support (gpu-admin-tools `is_ppcie_query_supported`).
    pub fn supports_ppcie(&self) -> bool {
        self.chip.hopper
    }

    pub fn query_ppcie_mode(&self) -> Result<PpcieMode> {
        ensure!(
            self.supports_ppcie(),
            "{}: {} does not support PPCIE (Hopper only)",
            self.bdf(),
            self.chip.name
        );
        self.wait_for_boot()?;
        Ok(ppcie_state(
            read_state(&self.pci, PPCIE_STATE_HOPPER)?,
            PPCIE_STATE_HOPPER_BIT,
        ))
    }

    /// Takes effect on reset, and only once every GPU and switch on the
    /// baseboard carries the same mode.
    pub fn set_ppcie_mode(&self, mode: PpcieMode) -> Result<()> {
        ensure!(
            self.supports_ppcie(),
            "{}: {} does not support PPCIE (Hopper only)",
            self.bdf(),
            self.chip.name
        );
        let _ = self.wait_for_boot();
        let rpc = FspRpc::emem(&self.pci)?;
        apply_ppcie_plan(&rpc, mode, true).with_context(|| format!("{}: set PPCIE", self.bdf()))
    }

    /// Function-level reset, then wait for the GPU to boot back up.
    /// This is what makes a previously set CC mode active.
    pub fn reset(&self) -> Result<()> {
        self.pci.sysfs_reset()?;
        self.wait_for_boot()
    }
}

fn ppcie_state(reg: u32, bit: u32) -> PpcieMode {
    if reg & bit == bit {
        PpcieMode::On
    } else {
        PpcieMode::Off
    }
}

/// One PPCIE-capable NVSwitch generation. Two values name it. `generation`
/// follows from the PCI device ID ([`NvSwitchGeneration::from_device_id`]).
/// That ID is readable before BAR access. `boot0` is what the mapped switch
/// reports in `NV_PMC_BOOT_0`. gpu-admin-tools keeps both keys:
/// `_NVSWITCH_METADATA` in `gpu/properties.py` and `NVSWITCH_MAP` in
/// `nvidia_gpu_tools.py`.
pub struct Switch {
    pub name: &'static str,
    pub generation: NvSwitchGeneration,
    pub boot0: u32,
    /// Reads 0xff once the FSP has finished booting the switch.
    pub boot_complete: u32,
}

/// LimeRock ([`NvSwitchGeneration::Lr10`], boot0 0x6000a1) is absent. It has
/// no FSP and therefore no PRC knobs (gpu-admin-tools `nvidia_gpu_tools.py`:
/// `has_fsp` is `is_laguna_plus`).
pub const SWITCHES: &[Switch] = &[Switch {
    name: "NVSwitch_gen3",
    generation: NvSwitchGeneration::Ls10,
    boot0: 0x7000a1,
    boot_complete: 0x660bc,
}];

pub fn switch_for(boot0: u32) -> Option<&'static Switch> {
    SWITCHES.iter().find(|s| s.boot0 == boot0)
}

/// The row for the PCI device ID of a function
/// [`crate::platform::is_nvswitch`] accepts, without opening it.  `None` for
/// LimeRock and for an ID in neither driver list.  LimeRock has no PPCIE.
/// The row follows from the device ID alone.  It is also the row for the
/// eight bridge IDs of the LS10 driver list.  [`NvSwitch::open`] checks
/// `NV_PMC_BOOT_0` of the mapped function.
pub fn switch_for_device(device: u16) -> Option<&'static Switch> {
    let generation = NvSwitchGeneration::from_device_id(device)?;
    SWITCHES.iter().find(|s| s.generation == generation)
}

/// PCI addresses of all NVIDIA NVSwitches on the node, sorted.  Every
/// generation is listed, with or without PPCIE.  [`NvSwitch::open`] returns
/// an error for a switch without PPCIE.
pub fn discover_switches(sysfs: &Sysfs) -> Result<Vec<String>> {
    crate::nvlink::discover_switches(sysfs).context("discover NVSwitch PCI functions")
}

/// One NVSwitch.  PPCIE is the only mode it carries; there is no
/// per-switch CC.
pub struct NvSwitch {
    pci: PciDev,
    pub switch: &'static Switch,
}

impl NvSwitch {
    pub fn open(bdf: &str) -> Result<Self> {
        Self::open_in(&Sysfs::default(), bdf)
    }

    pub fn open_in(sysfs: &Sysfs, bdf: &str) -> Result<Self> {
        let pci = PciDev::open_in(sysfs, bdf)?;
        ensure!(
            u32::from(pci.vendor) == vendor::NVIDIA,
            "{}: vendor {:#06x} is not NVIDIA",
            pci.bdf,
            pci.vendor
        );
        let boot0 = pci.read32(NV_PMC_BOOT_0);
        ensure!(boot0 != 0xffff_ffff, "{}: BAR0 not accessible", pci.bdf);
        let switch = switch_for(boot0).with_context(|| {
            format!(
                "{}: NV_PMC_BOOT_0 {boot0:#010x} is not a PPCIE-capable NVSwitch",
                pci.bdf
            )
        })?;
        Ok(Self { pci, switch })
    }

    pub fn enumerate(sysfs: &Sysfs) -> Result<Vec<NvSwitch>> {
        discover_switches(sysfs)?
            .iter()
            .map(|bdf| NvSwitch::open_in(sysfs, bdf))
            .collect()
    }

    pub fn bdf(&self) -> &str {
        &self.pci.bdf
    }

    pub fn wait_for_boot(&self) -> Result<()> {
        poll("NVSwitch boot complete", Duration::from_secs(10), || {
            self.pci.read32(self.switch.boot_complete) == BOOT_COMPLETE_OK
        })?;

        Ok(())
    }

    pub fn query_ppcie_mode(&self) -> Result<PpcieMode> {
        self.wait_for_boot()?;
        Ok(ppcie_state(
            read_state(&self.pci, PPCIE_STATE_SWITCH)?,
            PPCIE_STATE_SWITCH_BIT,
        ))
    }

    /// EMEM, like Hopper: only Blackwell GPUs moved to MNOC, and
    /// gpu-admin-tools gives GPU and switch the same `FspFalcon`.
    pub fn set_ppcie_mode(&self, mode: PpcieMode) -> Result<()> {
        let _ = self.wait_for_boot();
        let rpc = FspRpc::emem(&self.pci)?;
        apply_ppcie_plan(&rpc, mode, false).with_context(|| format!("{}: set PPCIE", self.bdf()))
    }

    pub fn reset(&self) -> Result<()> {
        self.pci.sysfs_reset()?;
        self.wait_for_boot()
    }
}

fn apply_ppcie_plan(rpc: &FspRpc, mode: PpcieMode, bar0_decoupler: bool) -> Result<()> {
    // Probe first so firmware too old for PPCIE is reported as that, and
    // not as a failure of whichever knob the plan writes first.
    if let Err(err) = rpc.knob_read(fsp::KNOB_PPCIE) {
        if fsp::is_invalid_knob(&err) {
            bail!("firmware does not support PPCIE; a firmware update is required");
        }
        return Err(err);
    }
    for (knob, value) in ppcie_knob_plan(mode, bar0_decoupler) {
        rpc.knob_check_and_write(knob, value)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::fsp::fake::{Fault, Fsp};
    use super::*;
    use crate::testfs::{self, Fake};
    use rstest::{fixture, rstest};
    use std::sync::Arc;

    const BDF: &str = "0000:65:00.0";
    /// H100 SXM5, and the GH200 that is the same chip coherently attached.
    const GH100: u16 = 0x2330;
    const GH200: u16 = 0x2342;
    const GB100: u16 = 0x2901;
    const GR100: u16 = 0x3021;
    const GR102: u16 = 0x3080;
    /// A100: enumerable, but no CC.
    const AMPERE: u16 = 0x20b0;
    /// The NVSwitch of H100, an LS10, and the `NV_PMC_BOOT_0` gpu-admin-tools
    /// pairs with it.
    const NVSWITCH: u16 = testfs::H100_NVSWITCH;
    const NVSWITCH_CLASS: u32 = 0x068000;
    const NVSWITCH_GEN3: u32 = 0x7000a1;
    /// The NVSwitch of A100, an LR10, and its `NV_PMC_BOOT_0` likewise.
    const LIMEROCK: u16 = testfs::A100_NVSWITCH;
    const LIMEROCK_BOOT0: u32 = 0x6000a1;
    const GPU_CLASS: u32 = 0x030200;

    /// The registers here sit megabytes apart, so a BAR0 file is sparse.
    const BAR0_LEN: u64 = 16 << 20;

    #[fixture]
    fn fake() -> Fake {
        testfs::fake()
    }

    /// The whole chain: the message wanted is often a cause rather than the
    /// error at the top.
    fn why<T>(result: Result<T>) -> String {
        format!("{:#}", result.err().expect("an error"))
    }

    /// A booted GPU whose registers a model answers.  Opening one only reads
    /// BAR0, which a file can do; talking to its FSP needs a reply.
    fn modelled_gpu(devid: u16) -> (Fake, Arc<Fsp>, Gpu) {
        let fake = testfs::fake();
        fake.add_device(BDF, None);
        std::fs::write(fake.device(BDF).join("reset"), "").unwrap();

        let chip = chip_for(devid).expect("a CC-capable device id");
        let firmware = if chip.hopper {
            Fsp::emem()
        } else {
            Fsp::mnoc()
        };
        firmware.set_register(chip.boot_complete, BOOT_COMPLETE_OK);
        let gpu = Gpu {
            pci: PciDev::modelled(
                fake.device(BDF),
                BDF,
                0x10de,
                devid,
                Box::new(firmware.clone()),
            ),
            chip,
            c2c: is_c2c(devid),
        };

        (fake, firmware, gpu)
    }

    fn modelled_switch() -> (Fake, Arc<Fsp>, NvSwitch) {
        let fake = testfs::fake();
        fake.add_device(BDF, None);
        std::fs::write(fake.device(BDF).join("reset"), "").unwrap();

        let switch = switch_for(NVSWITCH_GEN3).expect("a PPCIE-capable switch");
        let firmware = Fsp::emem();
        firmware.set_register(switch.boot_complete, BOOT_COMPLETE_OK);
        let nvswitch = NvSwitch {
            pci: PciDev::modelled(
                fake.device(BDF),
                BDF,
                0x10de,
                NVSWITCH,
                Box::new(firmware.clone()),
            ),
            switch,
        };

        (fake, firmware, nvswitch)
    }

    #[test]
    fn chip_lookup() {
        assert_eq!(chip_for(0x2330).unwrap().name, "GH100"); // H100 SXM
        assert!(chip_for(0x2330).unwrap().hopper);
        assert_eq!(chip_for(0x2901).unwrap().name, "GB100");
        assert!(!chip_for(0x2901).unwrap().hopper);
        assert_eq!(chip_for(0x2b85).unwrap().name, "GB202");
        assert_eq!(chip_for(0x2b85).unwrap().boot_complete, 0xad00bc);
        assert!(chip_for(0x20b0).is_none()); // A100: no CC
    }

    #[rstest]
    #[case::gr100_start(0x3000, "GR100")]
    #[case::gr100_end(0x307f, "GR100")]
    #[case::gr102_start(0x3080, "GR102")]
    #[case::gr102_old_boundary(0x30bf, "GR102")]
    #[case::gr102_end(0x30ff, "GR102")]
    fn rubin_chip_ranges_match_upstream(#[case] devid: u16, #[case] name: &str) {
        let chip = chip_for(devid).unwrap();
        assert_eq!(chip.name, name);
        assert_eq!(chip.boot_complete, 0xad00bc);
        assert!(!chip.hopper);
        assert!(chip.c2c_cc_supported);
        assert!(chip_for(0x2fff).is_none());
        assert!(chip_for(0x3100).is_none());
    }

    #[test]
    fn cc_mode_roundtrip() {
        for mode in [CcMode::Off, CcMode::On, CcMode::DevTools] {
            assert_eq!(mode.to_string().parse::<CcMode>().unwrap(), mode);
        }
        assert!("auto".parse::<CcMode>().is_err());
    }

    #[rstest]
    #[case::off(PpcieMode::Off)]
    #[case::on(PpcieMode::On)]
    fn ppcie_mode_roundtrip(#[case] mode: PpcieMode) {
        assert_eq!(mode.to_string().parse::<PpcieMode>().unwrap(), mode);
    }

    #[rstest]
    #[case::devtools("devtools")]
    #[case::empty("")]
    fn ppcie_has_no_devtools_variant(#[case] input: &str) {
        assert!(input.parse::<PpcieMode>().is_err());
    }

    #[rstest]
    #[case::gpu(true)]
    #[case::nvswitch(false)]
    fn enabling_ppcie_turns_cc_off_first(#[case] bar0_decoupler: bool) {
        let plan = ppcie_knob_plan(PpcieMode::On, bar0_decoupler);
        let position = |knob| {
            plan.iter()
                .position(|(k, _)| *k == knob)
                .unwrap_or_else(|| panic!("{knob:#x} is not in the plan: {plan:x?}"))
        };
        let ccm = position(fsp::KNOB_CCM);

        assert!(
            ccm < position(fsp::KNOB_PPCIE),
            "CC must be cleared before PPCIE is set: {plan:x?}"
        );
        assert_eq!(plan[ccm].1, 0);
        assert_eq!(plan.iter().find(|(k, _)| *k == fsp::KNOB_CCD).unwrap().1, 0);
    }

    /// The whole sequence, in gpu-admin-tools' order (`set_ppcie_mode`):
    /// these are persistent firmware writes, so an intermediate state that
    /// upstream never goes through is one no hardware has ever been in.
    #[rstest]
    fn the_ppcie_plan_is_the_one_upstream_writes() {
        assert_eq!(
            ppcie_knob_plan(PpcieMode::On, true),
            [
                (fsp::KNOB_2, 0),
                (fsp::KNOB_4, 0),
                (fsp::KNOB_CCD, 0),
                (fsp::KNOB_CCM, 0),
                (fsp::KNOB_34, 0),
                (fsp::KNOB_BAR0_DECOUPLER, 2),
                (fsp::KNOB_PPCIE, 1),
            ]
        );
        assert_eq!(
            ppcie_knob_plan(PpcieMode::Off, true),
            [(fsp::KNOB_BAR0_DECOUPLER, 0), (fsp::KNOB_PPCIE, 0)]
        );
    }

    #[rstest]
    fn the_ppcie_knob_is_written_last() {
        for mode in [PpcieMode::Off, PpcieMode::On] {
            let plan = ppcie_knob_plan(mode, true);
            assert_eq!(plan.last().unwrap().0, fsp::KNOB_PPCIE);
            assert_eq!(plan.last().unwrap().1, u16::from(mode == PpcieMode::On));
        }
    }

    #[rstest]
    #[case::gpu_on(PpcieMode::On, true, 2)]
    #[case::gpu_off(PpcieMode::Off, true, 0)]
    #[case::switch_on(PpcieMode::On, false, 0)]
    #[case::switch_off(PpcieMode::Off, false, 0)]
    fn bar0_decoupler_is_a_gpu_only_filter(
        #[case] mode: PpcieMode,
        #[case] bar0_decoupler: bool,
        #[case] expected: u16,
    ) {
        let plan = ppcie_knob_plan(mode, bar0_decoupler);
        let value = plan
            .iter()
            .find(|(k, _)| *k == fsp::KNOB_BAR0_DECOUPLER)
            .unwrap()
            .1;
        assert_eq!(value, expected);
    }

    #[rstest]
    fn disabling_ppcie_leaves_the_cc_knobs_alone() {
        let plan = ppcie_knob_plan(PpcieMode::Off, true);
        assert_eq!(
            plan,
            vec![(fsp::KNOB_BAR0_DECOUPLER, 0), (fsp::KNOB_PPCIE, 0)]
        );
    }

    #[rstest]
    #[case::hopper_off(0x0000_0000, PPCIE_STATE_HOPPER_BIT, PpcieMode::Off)]
    #[case::hopper_on(0x0000_0020, PPCIE_STATE_HOPPER_BIT, PpcieMode::On)]
    // CC and PPCIE share this register; its low bits are not PPCIE.
    #[case::hopper_cc_on(0x0000_0001, PPCIE_STATE_HOPPER_BIT, PpcieMode::Off)]
    #[case::switch_off(0x0000_0000, PPCIE_STATE_SWITCH_BIT, PpcieMode::Off)]
    #[case::switch_on(0x0000_0001, PPCIE_STATE_SWITCH_BIT, PpcieMode::On)]
    fn ppcie_state_decoding(#[case] reg: u32, #[case] bit: u32, #[case] expected: PpcieMode) {
        assert_eq!(ppcie_state(reg, bit), expected);
    }

    #[rstest]
    fn switch_lookup_is_laguna_plus_only() {
        assert_eq!(switch_for(0x7000a1).unwrap().name, "NVSwitch_gen3");
        assert_eq!(switch_for(0x7000a1).unwrap().boot_complete, 0x660bc);
        assert!(switch_for(LIMEROCK_BOOT0).is_none(), "LimeRock has no FSP");
    }

    /// One row holds both keys.  [`NvSwitch::open`] checks `NV_PMC_BOOT_0`
    /// alone.
    #[test]
    fn the_device_id_and_boot0_of_a_switch_find_the_same_row() {
        let by_device = switch_for_device(NVSWITCH).unwrap();

        assert!(std::ptr::eq(by_device, switch_for(NVSWITCH_GEN3).unwrap()));
        for bridge in 0x22a8..=0x22af {
            assert!(
                switch_for_device(bridge).is_some_and(|row| std::ptr::eq(by_device, row)),
                "{bridge:#06x} is in the LS10 driver list"
            );
        }
        assert_eq!(by_device.generation, NvSwitchGeneration::Ls10);
        assert!(switch_for_device(LIMEROCK).is_none(), "LimeRock has no FSP");
        assert!(
            switch_for_device(0x22b0).is_none(),
            "in neither driver list"
        );
        assert!(switch_for_device(GH100).is_none(), "a GPU");
    }

    #[rstest]
    #[case::h100(0x2330, true)]
    #[case::gb100(0x2901, false)]
    #[case::gb202(0x2b85, false)]
    #[case::gr100(GR100, false)]
    #[case::gr102(GR102, false)]
    fn ppcie_is_hopper_only(#[case] devid: u16, #[case] expected: bool) {
        assert_eq!(chip_for(devid).unwrap().hopper, expected);
    }

    #[rstest]
    #[case::gh200(GH200, true)]
    #[case::h100_sxm(GH100, false)]
    #[case::rubin_3041(0x3041, true)]
    #[case::rubin_307e(0x307e, true)]
    #[case::rubin_30ff(0x30ff, true)]
    #[case::rubin_pcie(GR100, false)]
    fn c2c_is_the_coherently_attached_parts(#[case] devid: u16, #[case] expected: bool) {
        assert_eq!(is_c2c(devid), expected);
    }

    #[rstest]
    fn discovery_lists_cc_capable_gpus_in_address_order(fake: Fake) {
        fake.add_pci_device("0000:65:00.0", 0x10de, GH100, GPU_CLASS, None);
        fake.add_pci_device("0000:03:00.0", 0x10de, GB100, GPU_CLASS, None);
        fake.add_pci_device("0000:04:00.0", 0x8086, 0x100e, 0x020000, None);
        fake.add_pci_device("0000:05:00.0", 0x10de, AMPERE, GPU_CLASS, None);
        fake.add_device("0000:06:00.0", None); // no ids to read
        fake.add_pci_device("0000:07:00.0", 0x10de, GR100, GPU_CLASS, None);
        fake.add_pci_device("0000:08:00.0", 0x10de, GR102, GPU_CLASS, None);
        std::fs::create_dir(fake.sysfs.devices().join("not-an-address")).unwrap();

        assert_eq!(
            discover(&fake.sysfs).unwrap(),
            [
                "0000:03:00.0",
                "0000:07:00.0",
                "0000:08:00.0",
                "0000:65:00.0"
            ]
        );
    }

    /// Vendor and class make a function a switch.  The device id only names
    /// its generation.  A LimeRock is listed beside a Laguna.
    #[rstest]
    fn switch_discovery_lists_nvidia_bridges_in_address_order(fake: Fake) {
        fake.add_nvswitch("0000:0a:00.0", NVSWITCH);
        fake.add_nvswitch("0000:09:00.0", LIMEROCK);
        fake.add_pci_device("0000:0b:00.0", 0x1af4, 0x1000, NVSWITCH_CLASS, None);
        fake.add_pci_device("0000:0c:00.0", 0x10de, GH100, GPU_CLASS, None);
        std::fs::create_dir(fake.sysfs.devices().join("not-an-address")).unwrap();

        assert_eq!(
            discover_switches(&fake.sysfs).unwrap(),
            ["0000:09:00.0", "0000:0a:00.0"]
        );
    }

    /// A caller told there are no GPUs would configure nothing and call it
    /// done.
    #[rstest]
    fn discovery_without_a_pci_tree_fails(fake: Fake) {
        std::fs::remove_dir(fake.sysfs.devices()).unwrap();

        assert!(discover(&fake.sysfs).is_err());
        assert!(discover_switches(&fake.sysfs).is_err());
    }

    #[rstest]
    fn opening_a_gpu_names_its_chip(fake: Fake) {
        fake.add_mappable_device(BDF, 0x10de, GH100, GPU_CLASS, BAR0_LEN);

        let gpu = Gpu::open_in(&fake.sysfs, BDF).unwrap();

        assert_eq!(gpu.chip.name, "GH100");
        assert_eq!((gpu.bdf(), gpu.devid()), (BDF, GH100));
        assert!(!gpu.c2c);
    }

    #[rstest]
    #[case::coherent_rubin("10de ffff * 1234 gpu GR100 coherent", "GR100", true, true)]
    #[case::coherent_hopper("10de ffff * 1234 gpu GH100 coherent", "GH100", true, false)]
    #[case::sxm_blackwell("10de ffff * 1234 gpu GB100 sxm", "GB100", false, false)]
    fn catalog_open_uses_the_verified_profile_and_attachment(
        fake: Fake,
        #[case] text: &str,
        #[case] name: &str,
        #[case] coherent: bool,
        #[case] coherent_cc: bool,
    ) {
        fake.add_mappable_device(BDF, 0x10de, 0xffff, GPU_CLASS, BAR0_LEN);
        std::fs::write(fake.device(BDF).join("subsystem_device"), "0x1234").unwrap();
        let catalog = crate::catalog::Catalog::parse(text).unwrap();
        let gpu = Gpu::open_in_with_catalog(&fake.sysfs, BDF, catalog).unwrap();
        assert_eq!(gpu.chip.name, name);
        assert_eq!(gpu.c2c, coherent);
        assert_eq!(gpu.chip.c2c_cc_supported, coherent_cc);
    }

    #[rstest]
    #[case::wrong_vendor(0x8086, GPU_CLASS, "0x1234", "not NVIDIA")]
    #[case::wrong_class(0x10de, NVSWITCH_CLASS, "0x1234", "not a GPU")]
    #[case::unmapped_subsystem(0x10de, GPU_CLASS, "0x1235", "absent from PCI catalog")]
    #[case::invalid_subsystem(0x10de, GPU_CLASS, "0x10000", "exceeds 16 bits")]
    fn catalog_refuses_unknown_hardware_before_bar_access(
        fake: Fake,
        #[case] vendor: u16,
        #[case] class: u32,
        #[case] subsystem: &str,
        #[case] expected: &str,
    ) {
        fake.add_pci_device(BDF, vendor, 0xffff, class, None);
        std::fs::write(fake.device(BDF).join("subsystem_device"), subsystem).unwrap();
        let catalog =
            crate::catalog::Catalog::parse("10de ffff * 1234 gpu GR100 coherent").unwrap();
        let error = why(Gpu::open_in_with_catalog(&fake.sysfs, BDF, catalog));
        assert!(error.contains(expected), "{error}");
        assert!(!fake.device(BDF).join("resource0").exists());
    }

    #[rstest]
    fn catalog_open_preserves_builtin_subsystem_distinctions(fake: Fake) {
        fake.add_mappable_device(BDF, 0x10de, 0x29bc, GPU_CLASS, BAR0_LEN);
        let catalog = crate::catalog::Catalog::parse("10de ffff * * gpu GR100 coherent").unwrap();
        for (subsystem, coherent) in [("0x1985", false), ("0x2045", true)] {
            std::fs::write(fake.device(BDF).join("subsystem_device"), subsystem).unwrap();
            let gpu = Gpu::open_in_with_catalog(&fake.sysfs, BDF, catalog).unwrap();
            assert_eq!(gpu.c2c, coherent);
            assert_eq!(gpu.chip.name, "GB102");
        }
    }

    #[rstest]
    #[case::unimplemented_profile(0xffff, "10de ffff * * gpu FutureGPU pcie")]
    #[case::wrong_kind(0xffff, "10de ffff * * nic GH100 pcie")]
    #[case::wrong_chip(0x2902, "10de 2902 * * gpu GH100 sxm")]
    #[case::unknown_attachment(0xffff, "10de ffff * * gpu GH100 unknown")]
    fn descriptive_profiles_do_not_authorize_bar_access(
        fake: Fake,
        #[case] device: u16,
        #[case] text: &str,
    ) {
        fake.add_pci_device(BDF, 0x10de, device, GPU_CLASS, None);
        std::fs::write(fake.device(BDF).join("subsystem_device"), "0x1234").unwrap();
        let catalog = crate::catalog::Catalog::parse(text).unwrap();
        let error = why(Gpu::open_in_with_catalog(&fake.sysfs, BDF, catalog));
        assert!(error.contains("unsupported NVIDIA GPU profile"), "{error}");
        assert!(!fake.device(BDF).join("resource0").exists());
    }

    #[rstest]
    fn opening_a_blackwell_gpu_waits_for_the_bar0_firewall(fake: Fake) {
        fake.add_mappable_device(BDF, 0x10de, GB100, GPU_CLASS, BAR0_LEN);

        assert_eq!(Gpu::open_in(&fake.sysfs, BDF).unwrap().chip.name, "GB100");
    }

    #[rstest]
    fn enumeration_opens_every_gpu_it_discovers(fake: Fake) {
        fake.add_mappable_device(BDF, 0x10de, GH100, GPU_CLASS, BAR0_LEN);

        let gpus = Gpu::enumerate(&fake.sysfs).unwrap();

        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].bdf(), BDF);
    }

    #[rstest]
    #[case::another_vendor(0x8086, GH100, "is not NVIDIA")]
    #[case::no_cc(0x10de, AMPERE, "is not a CC-capable GPU")]
    fn opening_refuses_what_is_not_a_cc_capable_gpu(
        fake: Fake,
        #[case] vendor: u16,
        #[case] devid: u16,
        #[case] expected: &str,
    ) {
        fake.add_mappable_device(BDF, vendor, devid, GPU_CLASS, BAR0_LEN);

        let err = why(Gpu::open_in(&fake.sysfs, BDF));

        assert!(err.contains(expected), "{err}");
    }

    /// A caller handed one of these would read it back as a register value.
    #[rstest]
    #[case::bar0_inaccessible(0xffff_ffff, "BAR0 not accessible")]
    #[case::security_fault(0xbadf_0200, "security-fault state")]
    #[case::security_fault_early(0xbad0_0200, "security-fault state")]
    fn opening_refuses_a_gpu_that_will_not_answer(
        fake: Fake,
        #[case] boot0: u32,
        #[case] expected: &str,
    ) {
        fake.add_mappable_device(BDF, 0x10de, GH100, GPU_CLASS, BAR0_LEN);
        fake.set_register(BDF, NV_PMC_BOOT_0 as u64, boot0);

        let err = why(Gpu::open_in(&fake.sysfs, BDF));

        assert!(err.contains(expected), "{err}");
    }

    /// The two entry points that read the running kernel, so all a test can
    /// hold them to is refusing an address before they look.
    #[rstest]
    fn opening_by_address_alone_reads_the_running_kernel() {
        assert!(Gpu::open("nonsense").is_err());
        assert!(NvSwitch::open("nonsense").is_err());
    }

    #[rstest]
    #[case::hopper_off(GH100, CC_STATE_HOPPER, 0x0, CcMode::Off)]
    #[case::hopper_on(GH100, CC_STATE_HOPPER, 0x1, CcMode::On)]
    #[case::hopper_devtools(GH100, CC_STATE_HOPPER, 0x3, CcMode::DevTools)]
    #[case::blackwell_off(GB100, CC_STATE_BLACKWELL, 0x0, CcMode::Off)]
    #[case::blackwell_on(GB100, CC_STATE_BLACKWELL, 0x1, CcMode::On)]
    #[case::rubin_off(GR100, CC_STATE_BLACKWELL, 0x0, CcMode::Off)]
    #[case::rubin_on(GR100, CC_STATE_BLACKWELL, 0x1, CcMode::On)]
    #[case::rubin_devtools(GR102, CC_STATE_BLACKWELL, 0x3, CcMode::DevTools)]
    fn a_gpu_reports_the_cc_mode_it_is_running(
        #[case] devid: u16,
        #[case] register: u32,
        #[case] state: u32,
        #[case] expected: CcMode,
    ) {
        let (_fake, firmware, gpu) = modelled_gpu(devid);
        firmware.set_register(register, state);

        assert_eq!(gpu.query_cc_mode().unwrap(), expected);
    }

    /// Boot-complete reading 0xff says the FSP is up, not that the register
    /// asked for next came back: 0xbadf0200 masks to a perfectly good "off".
    #[rstest]
    #[case::hopper_cc(GH100, CC_STATE_HOPPER)]
    #[case::blackwell_cc(GB100, CC_STATE_BLACKWELL)]
    fn a_cc_state_that_is_a_failed_read_is_not_a_mode(#[case] devid: u16, #[case] register: u32) {
        let (_fake, firmware, gpu) = modelled_gpu(devid);
        firmware.set_register(register, 0xbadf_0200);

        let err = why(gpu.query_cc_mode());

        assert!(err.contains("failed read"), "{err}");
    }

    /// Devtools without CC is not a mode, and there is no reading of the
    /// register that makes it one.
    #[rstest]
    fn a_gpu_in_a_cc_state_that_is_not_one_is_reported() {
        let (_fake, firmware, gpu) = modelled_gpu(GH100);
        firmware.set_register(CC_STATE_HOPPER, 0x2);

        let err = why(gpu.query_cc_mode());

        assert!(err.contains("invalid CC state"), "{err}");
    }

    #[rstest]
    #[case::hopper_on(GH100, CcMode::On, &[(fsp::KNOB_CCM, 1), (fsp::KNOB_CCD, 0), (fsp::KNOB_BAR0_DECOUPLER, 2)])]
    #[case::hopper_devtools(GH100, CcMode::DevTools, &[(fsp::KNOB_CCM, 1), (fsp::KNOB_CCD, 1), (fsp::KNOB_BAR0_DECOUPLER, 0)])]
    #[case::hopper_off(GH100, CcMode::Off, &[(fsp::KNOB_CCM, 0), (fsp::KNOB_CCD, 0), (fsp::KNOB_BAR0_DECOUPLER, 0)])]
    #[case::blackwell_on(GB100, CcMode::On, &[(fsp::KNOB_CCM, 1), (fsp::KNOB_CCD, 0)])]
    fn setting_a_cc_mode_writes_the_knobs_it_means(
        #[case] devid: u16,
        #[case] mode: CcMode,
        #[case] expected: &[(u32, u16)],
    ) {
        let (_fake, firmware, gpu) = modelled_gpu(devid);

        gpu.set_cc_mode(mode).unwrap();

        for (knob, value) in expected {
            assert_eq!(firmware.knob(*knob), Some(*value), "knob {knob:#x}");
        }
    }

    /// Both PPCIE and the three Hopper knobs that predate CC are mutually
    /// exclusive with it in the firmware.
    #[rstest]
    fn enabling_cc_on_hopper_clears_what_conflicts_with_it() {
        let (_fake, firmware, gpu) = modelled_gpu(GH100);
        for knob in [fsp::KNOB_2, fsp::KNOB_4, fsp::KNOB_34, fsp::KNOB_PPCIE] {
            firmware.set_knob(knob, 1);
        }

        gpu.set_cc_mode(CcMode::On).unwrap();

        for knob in [fsp::KNOB_2, fsp::KNOB_4, fsp::KNOB_34, fsp::KNOB_PPCIE] {
            assert_eq!(firmware.knob(knob), Some(0), "knob {knob:#x}");
        }
    }

    /// Firmware without a PPCIE knob has no PPCIE to clear.
    #[rstest]
    fn enabling_cc_on_firmware_without_the_ppcie_knob_goes_through() {
        let (_fake, firmware, gpu) = modelled_gpu(GH100);
        firmware.forget_knob(fsp::KNOB_PPCIE);

        gpu.set_cc_mode(CcMode::On).unwrap();

        assert_eq!(firmware.knob(fsp::KNOB_CCM), Some(1));
    }

    /// Any other failure reading it is one, though: CC would go on with
    /// PPCIE left in an unknown state.
    #[rstest]
    fn enabling_cc_stops_if_the_ppcie_knob_will_not_read() {
        let (_fake, firmware, gpu) = modelled_gpu(GH100);
        firmware.fail_knob(fsp::KNOB_PPCIE, Fault::Completion(0x5));

        let err = why(gpu.set_cc_mode(CcMode::On));

        assert!(err.contains("completion code 0x5"), "{err}");
        assert_eq!(firmware.knob(fsp::KNOB_CCM), Some(0));
    }

    /// Hopper/Blackwell C2C enablement is refused before anything is written.
    #[rstest]
    #[case::gh200(GH200)]
    #[case::gb200(0x2941)]
    fn enabling_cc_on_a_hopper_or_blackwell_c2c_gpu_is_refused(
        #[case] devid: u16,
        #[values(CcMode::On, CcMode::DevTools)] mode: CcMode,
    ) {
        let (_fake, firmware, gpu) = modelled_gpu(devid);
        assert!(gpu.c2c);

        let err = why(gpu.set_cc_mode(mode));

        assert!(
            err.contains("not supported on Hopper/Blackwell C2C"),
            "{err}"
        );
        assert_eq!(firmware.writes(), 0);
    }

    /// Rubin uses the Blackwell MNOC path, including on coherent variants.
    /// Its CC transition must not touch the Hopper-only knobs.
    #[rstest]
    fn rubin_cc_modes_use_mnoc_and_preserve_other_knobs(
        #[values(GR100, GR102, 0x3041, 0x307e, 0x30ff)] devid: u16,
        #[values(CcMode::On, CcMode::DevTools, CcMode::Off)] mode: CcMode,
    ) {
        let (_fake, firmware, gpu) = modelled_gpu(devid);
        firmware.set_knob(fsp::KNOB_CCM, u16::from(mode == CcMode::Off));
        firmware.set_knob(fsp::KNOB_CCD, u16::from(mode != CcMode::DevTools));
        let untouched = [
            fsp::KNOB_2,
            fsp::KNOB_4,
            fsp::KNOB_34,
            fsp::KNOB_PPCIE,
            fsp::KNOB_BAR0_DECOUPLER,
        ];
        for knob in untouched {
            firmware.set_knob(knob, 1);
        }

        gpu.set_cc_mode(mode).unwrap();

        assert_eq!(firmware.writes(), 2);

        assert_eq!(
            firmware.knob(fsp::KNOB_CCM),
            Some(u16::from(mode != CcMode::Off))
        );
        assert_eq!(
            firmware.knob(fsp::KNOB_CCD),
            Some(u16::from(mode == CcMode::DevTools))
        );
        for knob in untouched {
            assert_eq!(firmware.knob(knob), Some(1), "knob {knob:#x}");
        }
    }

    /// Turning it off there is not raising it, so that still goes through.
    #[rstest]
    fn disabling_cc_on_a_c2c_gpu_goes_through() {
        let (_fake, firmware, gpu) = modelled_gpu(GH200);
        firmware.set_knob(fsp::KNOB_CCM, 1);

        gpu.set_cc_mode(CcMode::Off).unwrap();

        assert_eq!(firmware.knob(fsp::KNOB_CCM), Some(0));
    }

    #[rstest]
    #[case::off(0x0000_0000, PpcieMode::Off)]
    #[case::on(0x0000_0020, PpcieMode::On)]
    fn a_hopper_gpu_reports_the_ppcie_mode_it_is_running(
        #[case] state: u32,
        #[case] expected: PpcieMode,
    ) {
        let (_fake, firmware, gpu) = modelled_gpu(GH100);
        firmware.set_register(PPCIE_STATE_HOPPER, state);

        assert!(gpu.supports_ppcie());
        assert_eq!(gpu.query_ppcie_mode().unwrap(), expected);
    }

    #[rstest]
    fn a_gpu_ppcie_state_that_is_a_failed_read_is_not_a_mode() {
        let (_fake, firmware, gpu) = modelled_gpu(GH100);
        firmware.set_register(PPCIE_STATE_HOPPER, 0xbadf_0200);

        let err = why(gpu.query_ppcie_mode());

        assert!(err.contains("failed read"), "{err}");
    }

    #[rstest]
    #[case::blackwell(GB100)]
    #[case::gr100(GR100)]
    #[case::gr102(GR102)]
    fn a_post_hopper_gpu_has_no_ppcie_mode_either_way(#[case] devid: u16) {
        let (_fake, _firmware, gpu) = modelled_gpu(devid);
        assert!(!gpu.supports_ppcie());

        for err in [
            why(gpu.query_ppcie_mode()),
            why(gpu.set_ppcie_mode(PpcieMode::On)),
        ] {
            assert!(err.contains("does not support PPCIE"), "{err}");
        }
    }

    #[rstest]
    fn setting_ppcie_on_a_gpu_clears_its_cc_knobs_first() {
        let (_fake, firmware, gpu) = modelled_gpu(GH100);
        firmware.set_knob(fsp::KNOB_CCM, 1);

        gpu.set_ppcie_mode(PpcieMode::On).unwrap();

        assert_eq!(firmware.knob(fsp::KNOB_CCM), Some(0));
        assert_eq!(firmware.knob(fsp::KNOB_PPCIE), Some(1));
        assert_eq!(firmware.knob(fsp::KNOB_BAR0_DECOUPLER), Some(2));
    }

    #[rstest]
    fn setting_ppcie_on_firmware_without_the_knob_says_so() {
        let (_fake, firmware, gpu) = modelled_gpu(GH100);
        firmware.forget_knob(fsp::KNOB_PPCIE);

        let err = why(gpu.set_ppcie_mode(PpcieMode::On));

        assert!(err.contains("firmware does not support PPCIE"), "{err}");
        assert_eq!(firmware.writes(), 0);
    }

    #[rstest]
    fn setting_ppcie_reports_a_failure_that_is_not_a_missing_knob() {
        let (_fake, firmware, gpu) = modelled_gpu(GH100);
        firmware.fail(Fault::Completion(0x5));

        let err = why(gpu.set_ppcie_mode(PpcieMode::On));

        assert!(err.contains("set PPCIE"), "{err}");
        assert!(err.contains("completion code 0x5"), "{err}");
    }

    #[rstest]
    fn resetting_a_gpu_goes_through_sysfs_and_waits_for_boot() {
        let (fake, _firmware, gpu) = modelled_gpu(GH100);

        gpu.reset().unwrap();

        assert_eq!(
            std::fs::read_to_string(fake.device(BDF).join("reset")).unwrap(),
            "1"
        );
    }

    #[rstest]
    fn opening_a_switch_names_its_generation(fake: Fake) {
        fake.add_mappable_device(BDF, 0x10de, NVSWITCH, NVSWITCH_CLASS, BAR0_LEN);
        fake.set_register(BDF, NV_PMC_BOOT_0 as u64, NVSWITCH_GEN3);

        let switch = NvSwitch::open_in(&fake.sysfs, BDF).unwrap();

        assert_eq!((switch.switch.name, switch.bdf()), ("NVSwitch_gen3", BDF));
    }

    #[rstest]
    #[case::another_vendor(0x1af4, NVSWITCH, NVSWITCH_GEN3, "is not NVIDIA")]
    #[case::bar0_inaccessible(0x10de, NVSWITCH, 0xffff_ffff, "BAR0 not accessible")]
    #[case::limerock(0x10de, LIMEROCK, LIMEROCK_BOOT0, "not a PPCIE-capable NVSwitch")]
    fn opening_refuses_what_is_not_a_ppcie_capable_switch(
        fake: Fake,
        #[case] vendor: u16,
        #[case] device: u16,
        #[case] boot0: u32,
        #[case] expected: &str,
    ) {
        fake.add_mappable_device(BDF, vendor, device, NVSWITCH_CLASS, BAR0_LEN);
        fake.set_register(BDF, NV_PMC_BOOT_0 as u64, boot0);

        let err = why(NvSwitch::open_in(&fake.sysfs, BDF));

        assert!(err.contains(expected), "{err}");
    }

    #[rstest]
    fn switch_enumeration_opens_every_switch_it_discovers(fake: Fake) {
        fake.add_mappable_device(BDF, 0x10de, NVSWITCH, NVSWITCH_CLASS, BAR0_LEN);
        fake.set_register(BDF, NV_PMC_BOOT_0 as u64, NVSWITCH_GEN3);

        let switches = NvSwitch::enumerate(&fake.sysfs).unwrap();

        assert_eq!(switches.len(), 1);
        assert_eq!(switches[0].bdf(), BDF);
    }

    #[rstest]
    #[case::off(0x0000_0000, PpcieMode::Off)]
    #[case::on(0x0000_0001, PpcieMode::On)]
    fn a_switch_reports_the_ppcie_mode_it_is_running(
        #[case] state: u32,
        #[case] expected: PpcieMode,
    ) {
        let (_fake, firmware, switch) = modelled_switch();
        firmware.set_register(PPCIE_STATE_SWITCH, state);

        assert_eq!(switch.query_ppcie_mode().unwrap(), expected);
    }

    #[rstest]
    fn a_switch_ppcie_state_that_is_a_failed_read_is_not_a_mode() {
        let (_fake, firmware, switch) = modelled_switch();
        firmware.set_register(PPCIE_STATE_SWITCH, 0xbadf_0200);

        let err = why(switch.query_ppcie_mode());

        assert!(err.contains("failed read"), "{err}");
    }

    #[rstest]
    fn setting_ppcie_on_a_switch_leaves_the_decoupler_off() {
        let (_fake, firmware, switch) = modelled_switch();

        switch.set_ppcie_mode(PpcieMode::On).unwrap();

        assert_eq!(firmware.knob(fsp::KNOB_PPCIE), Some(1));
        assert_eq!(firmware.knob(fsp::KNOB_BAR0_DECOUPLER), Some(0));
    }

    #[rstest]
    fn resetting_a_switch_goes_through_sysfs_and_waits_for_boot() {
        let (fake, _firmware, switch) = modelled_switch();

        switch.reset().unwrap();

        assert_eq!(
            std::fs::read_to_string(fake.device(BDF).join("reset")).unwrap(),
            "1"
        );
    }
}

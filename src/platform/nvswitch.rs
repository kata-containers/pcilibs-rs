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

/// The generation of an NVSwitch that is a PCI function of its own. The
/// variants carry the chip names of NVIDIA's driver. The driver selects its
/// HAL from the PCI device ID (`_nvswitch_setup_hal` in
/// open-gpu-kernel-modules `src/common/nvswitch/kernel/nvswitch.c`). The
/// generation therefore needs no BAR access. The switches of HGX B200 and
/// later have no variant. They are managed through ConnectX PFs and are not
/// NVIDIA PCI functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvSwitchGeneration {
    /// LimeRock, the second generation, NVLink 3.0: DGX A100 and HGX A100.
    Lr10,
    /// Laguna, the third generation, NVLink 4.0: DGX and HGX H100 and H200.
    Ls10,
}

impl NvSwitchGeneration {
    /// `nvswitch_lr10_device_ids` and `nvswitch_ls10_device_ids` in
    /// open-gpu-kernel-modules `src/common/nvswitch/kernel/nvswitch.c`.
    /// `None` is an ID in neither list. `nvswitch_probe` returns `-EINVAL`
    /// for it. Ask only for a function [`super::is_nvswitch`] accepts.
    /// The driver matches vendor and class before the ID. Its source
    /// divides the LS10 list into three parts. 0x22a0 to 0x22a7 are "PCIE
    /// endpoint to manage the NVLink switch HW". 0x22a8 to 0x22ab are
    /// "PCI-PCI Bridge, Laguna Switch Function 0". 0x22ac to 0x22af are
    /// "Non-Transparent Bridge, Laguna Switch Function 1". The driver
    /// selects the LS10 HAL for all sixteen.
    pub const fn from_device_id(device: u16) -> Option<Self> {
        match device {
            0x1ae8 | 0x1af0..=0x1aff => Some(Self::Lr10),
            0x22a0..=0x22af => Some(Self::Ls10),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::NvSwitchGeneration::{self, Lr10, Ls10};

    #[test]
    fn a_device_id_names_the_generation_the_driver_selects() {
        for (device, expected) in [
            (0x1ae7, None),
            (0x1ae8, Some(Lr10)),
            (0x1ae9, None),
            (0x1aef, None),
            (0x1af0, Some(Lr10)),
            (0x1af1, Some(Lr10)),
            (0x1aff, Some(Lr10)),
            (0x1b00, None),
            (0x229f, None),
            (0x22a0, Some(Ls10)),
            (0x22a3, Some(Ls10)),
            (0x22af, Some(Ls10)),
            (0x22b0, None),
        ] {
            assert_eq!(
                NvSwitchGeneration::from_device_id(device),
                expected,
                "{device:#06x}"
            );
        }
    }

    #[test]
    fn each_generation_has_as_many_ids_as_its_driver_list() {
        let count = |generation| {
            (0..=u16::MAX)
                .filter(|device| NvSwitchGeneration::from_device_id(*device) == Some(generation))
                .count()
        };
        assert_eq!((count(Lr10), count(Ls10)), (17, 16));
    }

    #[test]
    fn no_gpu_chip_shares_a_device_id_with_a_switch() {
        for device in 0..=u16::MAX {
            if NvSwitchGeneration::from_device_id(device).is_some() {
                assert!(crate::gpu::chip_for(device).is_none(), "{device:#06x}");
            }
        }
    }
}

// RUN: circt-opt --canonicalize %s | FileCheck %s

// Narrowing a memory to its used bits rebuilds the data type, which has to
// carry the layer color, and has to spell the mask width the way the memory
// verifier spells it or the rebuilt memory does not verify.

// CHECK-LABEL: firrtl.module public @ColoredUnusedBits
// CHECK: firrtl.mem
// CHECK-SAME: data flip: colored<uint<5>, @DV>
// CHECK-SAME: data: colored<uint<5>, @DV>, mask: uint<1>
firrtl.circuit "ColoredUnusedBits" {
  firrtl.layer @DV bind {}
  firrtl.module public @ColoredUnusedBits(
      in %clock: !firrtl.clock,
      in %addr: !firrtl.uint<4>,
      in %in_data: !firrtl.colored<uint<42>, @DV>,
      out %result_read: !firrtl.colored<uint<5>, @DV>) {
    %c1_ui1 = firrtl.constant 1 : !firrtl.uint<1>
    %m_read, %m_write = firrtl.mem Undefined
      { depth = 12 : i64, name = "Memory", portNames = ["read", "write"],
        readLatency = 0 : i32, writeLatency = 1 : i32 } :
        !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: colored<uint<42>, @DV>>,
        !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data: colored<uint<42>, @DV>, mask: uint<1>>
    %ra = firrtl.subfield %m_read[addr] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: colored<uint<42>, @DV>>
    firrtl.connect %ra, %addr : !firrtl.uint<4>, !firrtl.uint<4>
    %re = firrtl.subfield %m_read[en] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: colored<uint<42>, @DV>>
    firrtl.connect %re, %c1_ui1 : !firrtl.uint<1>, !firrtl.uint<1>
    %rc = firrtl.subfield %m_read[clk] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: colored<uint<42>, @DV>>
    firrtl.connect %rc, %clock : !firrtl.clock, !firrtl.clock
    %rd = firrtl.subfield %m_read[data] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: colored<uint<42>, @DV>>
    %rs = firrtl.bits %rd 41 to 37 : (!firrtl.colored<uint<42>, @DV>) -> !firrtl.colored<uint<5>, @DV>
    firrtl.connect %result_read, %rs : !firrtl.colored<uint<5>, @DV>, !firrtl.colored<uint<5>, @DV>
    %wa = firrtl.subfield %m_write[addr] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data: colored<uint<42>, @DV>, mask: uint<1>>
    firrtl.connect %wa, %addr : !firrtl.uint<4>, !firrtl.uint<4>
    %we = firrtl.subfield %m_write[en] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data: colored<uint<42>, @DV>, mask: uint<1>>
    firrtl.connect %we, %c1_ui1 : !firrtl.uint<1>, !firrtl.uint<1>
    %wc = firrtl.subfield %m_write[clk] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data: colored<uint<42>, @DV>, mask: uint<1>>
    firrtl.connect %wc, %clock : !firrtl.clock, !firrtl.clock
    %wd = firrtl.subfield %m_write[data] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data: colored<uint<42>, @DV>, mask: uint<1>>
    firrtl.connect %wd, %in_data : !firrtl.colored<uint<42>, @DV>, !firrtl.colored<uint<42>, @DV>
    %wm = firrtl.subfield %m_write[mask] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data: colored<uint<42>, @DV>, mask: uint<1>>
    firrtl.connect %wm, %c1_ui1 : !firrtl.uint<1>, !firrtl.uint<1>
  }
}

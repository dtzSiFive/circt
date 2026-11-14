// RUN: circt-opt --canonicalize %s | FileCheck %s

// Narrowing a memory to its used bits rebuilds the data type, which has to
// carry the layer color, and with it the color of the port fields.

// CHECK-LABEL: firrtl.module public @ColoredUnusedBits
// CHECK: firrtl.mem
// CHECK-SAME: data flip: colored<uint<5>, @DV>
// CHECK-SAME: data: colored<uint<5>, @DV>, mask: colored<uint<1>, @DV>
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
        !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data flip: colored<uint<42>, @DV>>,
        !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data: colored<uint<42>, @DV>, mask: colored<uint<1>, @DV>>
    %ra = firrtl.subfield %m_read[addr] : !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data flip: colored<uint<42>, @DV>>
    firrtl.connect %ra, %addr : !firrtl.colored<uint<4>, @DV>, !firrtl.uint<4>
    %re = firrtl.subfield %m_read[en] : !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data flip: colored<uint<42>, @DV>>
    firrtl.connect %re, %c1_ui1 : !firrtl.colored<uint<1>, @DV>, !firrtl.uint<1>
    %rc = firrtl.subfield %m_read[clk] : !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data flip: colored<uint<42>, @DV>>
    firrtl.connect %rc, %clock : !firrtl.colored<clock, @DV>, !firrtl.clock
    %rd = firrtl.subfield %m_read[data] : !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data flip: colored<uint<42>, @DV>>
    %rs = firrtl.bits %rd 41 to 37 : (!firrtl.colored<uint<42>, @DV>) -> !firrtl.colored<uint<5>, @DV>
    firrtl.connect %result_read, %rs : !firrtl.colored<uint<5>, @DV>, !firrtl.colored<uint<5>, @DV>
    %wa = firrtl.subfield %m_write[addr] : !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data: colored<uint<42>, @DV>, mask: colored<uint<1>, @DV>>
    firrtl.connect %wa, %addr : !firrtl.colored<uint<4>, @DV>, !firrtl.uint<4>
    %we = firrtl.subfield %m_write[en] : !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data: colored<uint<42>, @DV>, mask: colored<uint<1>, @DV>>
    firrtl.connect %we, %c1_ui1 : !firrtl.colored<uint<1>, @DV>, !firrtl.uint<1>
    %wc = firrtl.subfield %m_write[clk] : !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data: colored<uint<42>, @DV>, mask: colored<uint<1>, @DV>>
    firrtl.connect %wc, %clock : !firrtl.colored<clock, @DV>, !firrtl.clock
    %wd = firrtl.subfield %m_write[data] : !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data: colored<uint<42>, @DV>, mask: colored<uint<1>, @DV>>
    firrtl.connect %wd, %in_data : !firrtl.colored<uint<42>, @DV>, !firrtl.colored<uint<42>, @DV>
    %wm = firrtl.subfield %m_write[mask] : !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data: colored<uint<42>, @DV>, mask: colored<uint<1>, @DV>>
    firrtl.connect %wm, %c1_ui1 : !firrtl.colored<uint<1>, @DV>, !firrtl.uint<1>
  }
}

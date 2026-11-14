// RUN: circt-opt -pass-pipeline='builtin.module(firrtl.circuit(firrtl.module(firrtl-flatten-memory)))' %s | FileCheck %s

// FlattenMemory packs every leaf of a memory's data into one word, and a word
// has one color, so a memory whose data has several colors keeps its shape.
firrtl.circuit "Mixed" {
  firrtl.layer @DV bind {}

  // CHECK-LABEL: firrtl.module @Mixed
  // CHECK-NOT: firrtl.bitcast
  // CHECK: firrtl.mem {{.*}} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: bundle<x: uint<8>, y: colored<uint<8>, @DV>>>
  // CHECK-NOT: firrtl.bitcast
  firrtl.module @Mixed(in %clock: !firrtl.clock, in %addr: !firrtl.uint<4>, out %o: !firrtl.uint<8>) {
    %c1 = firrtl.constant 1 : !firrtl.uint<1>
    %m_r = firrtl.mem Undefined {depth = 16 : i64, name = "m", portNames = ["r"], readLatency = 1 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: bundle<x: uint<8>, y: colored<uint<8>, @DV>>>
    %ra = firrtl.subfield %m_r[addr] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: bundle<x: uint<8>, y: colored<uint<8>, @DV>>>
    firrtl.matchingconnect %ra, %addr : !firrtl.uint<4>
    %re = firrtl.subfield %m_r[en] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: bundle<x: uint<8>, y: colored<uint<8>, @DV>>>
    firrtl.matchingconnect %re, %c1 : !firrtl.uint<1>
    %rc = firrtl.subfield %m_r[clk] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: bundle<x: uint<8>, y: colored<uint<8>, @DV>>>
    firrtl.matchingconnect %rc, %clock : !firrtl.clock
    %rd = firrtl.subfield %m_r[data] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: bundle<x: uint<8>, y: colored<uint<8>, @DV>>>
    %rx = firrtl.subfield %rd[x] : !firrtl.bundle<x: uint<8>, y: colored<uint<8>, @DV>>
    firrtl.matchingconnect %o, %rx : !firrtl.uint<8>
  }

  // A memory whose every leaf has the same color is packed into a word of that
  // color.
  // CHECK-LABEL: firrtl.module @AllColored
  // CHECK: firrtl.mem {{.*}} : !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data flip: colored<uint<16>, @DV>>
  // CHECK: firrtl.bitcast {{.*}} : (!firrtl.colored<uint<16>, @DV>) -> !firrtl.bundle<x: colored<uint<8>, @DV>, y: colored<uint<8>, @DV>>
  firrtl.module @AllColored() {
    %m_r = firrtl.mem Undefined {depth = 16 : i64, name = "m", portNames = ["r"], readLatency = 1 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data flip: bundle<x: colored<uint<8>, @DV>, y: colored<uint<8>, @DV>>>
  }

  // An uncolored memory is still flattened.
  // CHECK-LABEL: firrtl.module @Uncolored
  // CHECK: firrtl.mem {{.*}} data flip: uint<16>
  firrtl.module @Uncolored() {
    %m_r = firrtl.mem Undefined {depth = 16 : i64, name = "m", portNames = ["r"], readLatency = 1 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data flip: bundle<x: uint<8>, y: uint<8>>>
  }
}

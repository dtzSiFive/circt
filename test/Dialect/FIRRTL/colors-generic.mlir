// RUN: circt-opt %s | circt-opt | FileCheck %s
// RUN: circt-opt %s --mlir-print-op-generic | circt-opt | FileCheck %s

// The colored type syntax survives the generic form, because a color is a
// parameter of an ordinary base type rather than a new type or an attribute
// that only the custom printer knows about.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
  }
  // CHECK-LABEL: firrtl.module @Test
  firrtl.module @Test() {
    // CHECK: !firrtl.colored<uint<8>, @DV>
    %a = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // CHECK: !firrtl.bundle<x: uint<7>, y: colored<uint<8>, @DV::@Trace>>
    %b = firrtl.wire : !firrtl.bundle<x: uint<7>, y: colored<uint<8>, @DV::@Trace>>
    // CHECK: !firrtl.vector<colored<uint<8>, @DV>, 2>
    %c = firrtl.wire : !firrtl.vector<colored<uint<8>, @DV>, 2>
    // CHECK: !firrtl.colored<const.asyncreset, @DV>
    %d = firrtl.wire : !firrtl.colored<const.asyncreset, @DV>
  }
}

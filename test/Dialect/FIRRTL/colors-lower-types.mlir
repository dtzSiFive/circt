// RUN: circt-opt --firrtl-lower-types %s | FileCheck %s

// LowerTypes hands each leaf its own type.  Because a color is written on the
// leaf and not on the aggregate, the color survives with no work in this pass:
// this is the property that decides the representation.
firrtl.circuit "Test" {
  firrtl.layer @Debug bind {}
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
  }

  firrtl.module @Test() {}

  // CHECK-LABEL: firrtl.module @Bundle
  firrtl.module @Bundle() {
    // CHECK: %w_opcode = firrtl.wire : !firrtl.uint<7>
    // CHECK: %w_globalId = firrtl.wire : !firrtl.colored<uint<128>, @Debug>
    %w = firrtl.wire : !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
  }

  // CHECK-LABEL: firrtl.module @Vector
  firrtl.module @Vector() {
    // CHECK: %v_0 = firrtl.wire : !firrtl.colored<uint<8>, @DV::@Trace>
    // CHECK: %v_1 = firrtl.wire : !firrtl.colored<uint<8>, @DV::@Trace>
    %v = firrtl.wire : !firrtl.vector<colored<uint<8>, @DV::@Trace>, 2>
  }

  // A whole-aggregate connect decomposes into one uncolored and one colored
  // leaf connect, which is the shape a later splitting pass needs.
  // CHECK-LABEL: firrtl.module @Connect
  // CHECK-SAME: in %in_opcode: !firrtl.uint<7>
  // CHECK-SAME: in %in_globalId: !firrtl.colored<uint<128>, @Debug>
  // CHECK-SAME: out %out_opcode: !firrtl.uint<7>
  // CHECK-SAME: out %out_globalId: !firrtl.colored<uint<128>, @Debug>
  firrtl.module @Connect(
      in %in: !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>,
      out %out: !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>) {
    // CHECK: firrtl.matchingconnect %out_opcode, %in_opcode : !firrtl.uint<7>
    // CHECK: firrtl.matchingconnect %out_globalId, %in_globalId : !firrtl.colored<uint<128>, @Debug>
    firrtl.matchingconnect %out, %in : !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
  }

  // A bitcast of a colored aggregate, which flattening a colored memory makes,
  // concatenates its leaves with their colors.
  // CHECK-LABEL: firrtl.module @BitCast
  firrtl.module @BitCast(
      in %in: !firrtl.bundle<a: colored<uint<4>, @DV>, b: colored<uint<4>, @DV>>,
      out %out: !firrtl.colored<uint<8>, @DV>) {
    // CHECK: %[[CAT:.+]] = firrtl.cat %in_a, %in_b : (!firrtl.colored<uint<4>, @DV>, !firrtl.colored<uint<4>, @DV>) -> !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.matchingconnect %out, %[[CAT]]
    %0 = firrtl.bitcast %in : (!firrtl.bundle<a: colored<uint<4>, @DV>, b: colored<uint<4>, @DV>>) -> !firrtl.colored<uint<8>, @DV>
    firrtl.matchingconnect %out, %0 : !firrtl.colored<uint<8>, @DV>
  }
}

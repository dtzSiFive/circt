// RUN: circt-opt --firrtl-infer-widths %s | FileCheck %s

// InferWidths rebuilds every type it solves a width for.  A rebuild that
// forgets a leaf's color is a silent miscompile with a clean test suite, so
// this pins the ground rebuild.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
  }
  firrtl.module @Test() {}

  // CHECK-LABEL: firrtl.module @Ground
  firrtl.module @Ground(in %src: !firrtl.uint<8>) {
    // CHECK: %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    %w = firrtl.wire : !firrtl.colored<uint, @DV>
    firrtl.connect %w, %src : !firrtl.colored<uint, @DV>, !firrtl.uint<8>
  }

  // CHECK-LABEL: firrtl.module @Aggregate
  firrtl.module @Aggregate(in %src: !firrtl.bundle<a: uint<3>, b: uint<9>>) {
    // CHECK: %w = firrtl.wire : !firrtl.bundle<a: uint<3>, b: colored<uint<9>, @DV::@Trace>>
    %w = firrtl.wire : !firrtl.bundle<a: uint, b: colored<uint, @DV::@Trace>>
    firrtl.connect %w, %src : !firrtl.bundle<a: uint, b: colored<uint, @DV::@Trace>>, !firrtl.bundle<a: uint<3>, b: uint<9>>
  }

  // CHECK-LABEL: firrtl.module @Vector
  firrtl.module @Vector(in %src: !firrtl.vector<uint<5>, 2>) {
    // CHECK: %w = firrtl.wire : !firrtl.vector<colored<uint<5>, @DV>, 2>
    %w = firrtl.wire : !firrtl.vector<colored<uint, @DV>, 2>
    firrtl.connect %w, %src : !firrtl.vector<colored<uint, @DV>, 2>, !firrtl.vector<uint<5>, 2>
  }
}

// RUN: circt-opt --firrtl-lower-types %s | FileCheck %s

// LowerTypes takes each field's own color with it, so lowering a probe of a
// mixed-color bundle gives one uncolored probe and one colored probe.  The
// color is on the leaf, so the pass needs no color awareness.

// CHECK-LABEL: firrtl.circuit "Test"
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}

  // CHECK: firrtl.module @Test(out %p_a: !firrtl.probe<uint<8>>, out %p_b: !firrtl.probe<uint<8>, @DV>)
  firrtl.module @Test(out %p: !firrtl.probe<bundle<a: uint<8>, b: colored<uint<8>, @DV>>>) {
    // CHECK: %w_a = firrtl.wire : !firrtl.uint<8>
    // CHECK: %w_b = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    %w = firrtl.wire : !firrtl.bundle<a: uint<8>, b: colored<uint<8>, @DV>>
    %r = firrtl.ref.send %w : !firrtl.bundle<a: uint<8>, b: colored<uint<8>, @DV>>
    firrtl.ref.define %p, %r : !firrtl.probe<bundle<a: uint<8>, b: colored<uint<8>, @DV>>>
  }
}

// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-infer-resets))' %s | FileCheck %s

// InferResets rewrites the type of every reset it infers.  The new kind of
// reset has to keep the layer color of the reset it replaces: a DV reset
// network is DV hardware whether its resets are sync or async.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}

  // CHECK-LABEL: firrtl.module @Test
  firrtl.module @Test(in %clk: !firrtl.clock, in %ar: !firrtl.asyncreset, in %d: !firrtl.uint<8>) {
    // CHECK: %src = firrtl.wire : !firrtl.colored<asyncreset, @DV>
    %src = firrtl.wire : !firrtl.colored<asyncreset, @DV>
    firrtl.connect %src, %ar : !firrtl.colored<asyncreset, @DV>, !firrtl.asyncreset
    // CHECK: %r = firrtl.wire : !firrtl.colored<asyncreset, @DV>
    %r = firrtl.wire : !firrtl.colored<reset, @DV>
    firrtl.connect %r, %src : !firrtl.colored<reset, @DV>, !firrtl.colored<asyncreset, @DV>
    %c0 = firrtl.constant 0 : !firrtl.uint<8>
    // CHECK: firrtl.regreset %clk, %r, %{{.+}} : !firrtl.clock, !firrtl.colored<asyncreset, @DV>, !firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>
    %q = firrtl.regreset %clk, %r, %c0 : !firrtl.clock, !firrtl.colored<reset, @DV>, !firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>
    firrtl.connect %q, %d : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
  }

  // A sync reset network keeps its color too, and so does a reset leaf inside
  // an aggregate.
  // CHECK-LABEL: firrtl.module @Sync
  firrtl.module @Sync(in %sr: !firrtl.uint<1>) {
    // CHECK: %w = firrtl.wire : !firrtl.bundle<a: colored<uint<1>, @DV>, b: uint<8>>
    %w = firrtl.wire : !firrtl.bundle<a: colored<reset, @DV>, b: uint<8>>
    %wa = firrtl.subfield %w[a] : !firrtl.bundle<a: colored<reset, @DV>, b: uint<8>>
    firrtl.connect %wa, %sr : !firrtl.colored<reset, @DV>, !firrtl.uint<1>
  }
}

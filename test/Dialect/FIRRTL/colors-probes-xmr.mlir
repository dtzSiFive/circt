// RUN: circt-opt %s --firrtl-lower-xmr | FileCheck %s

// LowerXMR moves the resolved type onto the XMR that reads it.  A probe of
// colored hardware keeps its color in its layer, and the read stands where
// the layer is enabled, so the read is uncolored.  The pass itself needs no
// color awareness.

// CHECK-LABEL: firrtl.circuit "xmr"
firrtl.circuit "xmr" {
  firrtl.layer @DV bind {}

  // CHECK: firrtl.module @xmr(out %o: !firrtl.colored<uint<2>, @DV>)
  firrtl.module @xmr(out %o: !firrtl.colored<uint<2>, @DV>) attributes {layers = [@DV]} {
    // CHECK: %w = firrtl.wire sym @[[wSym:[a-zA-Z0-9_]+]] : !firrtl.colored<uint<2>, @DV>
    %w = firrtl.wire : !firrtl.colored<uint<2>, @DV>
    %r = firrtl.ref.send %w : !firrtl.colored<uint<2>, @DV>
    // CHECK-NOT: firrtl.ref.resolve
    %x = firrtl.ref.resolve %r : !firrtl.probe<colored<uint<2>, @DV>>
    // CHECK: %[[XMR:.+]] = firrtl.xmr.deref @xmrPath : !firrtl.uint<2>
    // CHECK: firrtl.connect %o, %[[XMR]] : !firrtl.colored<uint<2>, @DV>, !firrtl.uint<2>
    firrtl.connect %o, %x : !firrtl.colored<uint<2>, @DV>, !firrtl.uint<2>
  }
}

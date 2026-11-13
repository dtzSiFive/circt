// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-specialize-layers))' --split-input-file %s | FileCheck %s

// A socket's color specializes as a probe's does: disabling it removes the
// socket and the obligation together, and enabling a layer it is nested in
// renames it.  Sockets are made after enabled layers are specialized away,
// so a socket's own color is never enabled.

// Disabling the color removes the socket outright, not merely its color.
// The declaration goes with the build it belonged to, and so does the
// obligation it raised: the coverage law is satisfied vacuously rather
// than left with an undriven socket naming a layer that no longer
// exists.
// CHECK-LABEL: firrtl.circuit "DisableColor"
firrtl.circuit "DisableColor" attributes {disable_layers = [@Test]} {
  firrtl.layer @Test bind {}
  // CHECK: firrtl.module @DisableColor
  // CHECK-NOT: firrtl.socket
  // CHECK-NOT: firrtl.drive
  firrtl.module @DisableColor(in %v: !firrtl.uint<8>) {
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    firrtl.layerblock @Test {
      firrtl.drive %cfg_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
      %n = firrtl.node interesting_name %cfg : !firrtl.uint<8>
    }
  }
}

// -----

// The routed case, disabled: the port, the declaration, the delegate,
// and the drive all go.  The socket port is erased from both the child's
// signature and the parent's instance, exactly as a disabled probe port
// is.
// CHECK-LABEL: firrtl.circuit "DisableRouted"
firrtl.circuit "DisableRouted" attributes {disable_layers = [@Test]} {
  firrtl.layer @Test bind {}
  // CHECK: firrtl.module @Leaf()
  // CHECK-NOT: firrtl.socket
  firrtl.module @Leaf(out %cap: !firrtl.socket<uint<8>, @Test>) {
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @Test>
  }
  // CHECK: firrtl.module @DisableRouted
  firrtl.module @DisableRouted(in %v: !firrtl.uint<8>) {
    // CHECK: firrtl.instance leaf @Leaf()
    // CHECK-NOT: firrtl.drive
    %leaf_cap = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<8>, @Test>)
    firrtl.layerblock @Test {
      firrtl.drive %leaf_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    }
  }
}

// -----

// Partial specialization of a nest: enabling the outer layer re-roots the
// inner one, and a socket colored with it keeps a color under the new name.
// A socket's color is a layer reference like any other and is renamed with
// it.
// CHECK-LABEL: firrtl.circuit "NestedColor"
firrtl.circuit "NestedColor" attributes {enable_layers = [@A]} {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  // CHECK: firrtl.layer @A_B
  firrtl.module @NestedColor(in %v: !firrtl.uint<8>) {
    // CHECK: %y, %y_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A_B>
    %y, %y_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A::@B>
    firrtl.layerblock @A {
      // CHECK: firrtl.layerblock @A_B
      firrtl.layerblock @A::@B {
        // CHECK: firrtl.drive %y_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A_B>
        firrtl.drive %y_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A::@B>
      }
    }
  }
}

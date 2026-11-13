// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-specialize-layers))' %s | FileCheck %s

// Specializing a layer specializes the colors that name it, wherever they
// appear.  A probe of colored hardware is deleted when its layer is disabled,
// exactly as a probe with the layer in its parameter is.

// Enabling the layer removes the color: the data now exists in every build.
// CHECK-LABEL: firrtl.circuit "Enable"
firrtl.circuit "Enable" attributes {enable_layers = [@DV]} {
  // CHECK-NOT: firrtl.layer @DV
  firrtl.layer @DV bind {}

  // CHECK: firrtl.module private @Child(out %p: !firrtl.probe<uint<8>>)
  firrtl.module private @Child(out %p: !firrtl.probe<colored<uint<8>, @DV>>) {
    // CHECK: %w = firrtl.wire : !firrtl.uint<8>
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // CHECK: %[[R:.+]] = firrtl.ref.send %w : !firrtl.uint<8>
    %r = firrtl.ref.send %w : !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.ref.define %p, %[[R]] : !firrtl.probe<uint<8>>
    firrtl.ref.define %p, %r : !firrtl.probe<colored<uint<8>, @DV>>
  }

  // CHECK: firrtl.module @Enable()
  firrtl.module @Enable() {
    // CHECK: firrtl.instance foo @Child(out p: !firrtl.probe<uint<8>>)
    %foo_p = firrtl.instance foo @Child(out p: !firrtl.probe<colored<uint<8>, @DV>>)
    // CHECK-NOT: firrtl.layerblock
    firrtl.layerblock @DV {
      // CHECK: firrtl.ref.resolve %foo_p : !firrtl.probe<uint<8>>
      %v = firrtl.ref.resolve %foo_p : !firrtl.probe<colored<uint<8>, @DV>>
    }
  }
}

// Disabling the layer deletes the probe and the port that carries it.
// CHECK-LABEL: firrtl.circuit "Disable"
firrtl.circuit "Disable" attributes {disable_layers = [@DV]} {
  // CHECK-NOT: firrtl.layer @DV
  firrtl.layer @DV bind {}

  // CHECK: firrtl.module private @Child()
  firrtl.module private @Child(out %p: !firrtl.probe<colored<uint<8>, @DV>>) {
    // CHECK-NOT: firrtl.layerblock
    firrtl.layerblock @DV {
      %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
      %r = firrtl.ref.send %w : !firrtl.colored<uint<8>, @DV>
      firrtl.ref.define %p, %r : !firrtl.probe<colored<uint<8>, @DV>>
    }
  }

  // CHECK: firrtl.module @Disable()
  firrtl.module @Disable() {
    // CHECK: firrtl.instance foo @Child()
    %foo_p = firrtl.instance foo @Child(out p: !firrtl.probe<colored<uint<8>, @DV>>)
    // CHECK-NOT: firrtl.ref.resolve
    firrtl.layerblock @DV {
      %v = firrtl.ref.resolve %foo_p : !firrtl.probe<colored<uint<8>, @DV>>
    }
  }
}

// A nested layer being enabled renames the colors of its children.
// CHECK-LABEL: firrtl.circuit "Rename"
firrtl.circuit "Rename" attributes {enable_layers = [@DV]} {
  // CHECK: firrtl.layer @DV_Trace
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
  }

  // CHECK: firrtl.module @Rename(out %p: !firrtl.probe<uint<8>, @DV_Trace>)
  firrtl.module @Rename(out %p: !firrtl.probe<colored<uint<8>, @DV::@Trace>>) {
    // CHECK: %w = firrtl.wire : !firrtl.colored<uint<8>, @DV_Trace>
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV::@Trace>
    %r = firrtl.ref.send %w : !firrtl.colored<uint<8>, @DV::@Trace>
    firrtl.ref.define %p, %r : !firrtl.probe<colored<uint<8>, @DV::@Trace>>
  }
}

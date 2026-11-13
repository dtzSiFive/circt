// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-specialize-layers{enable-only=true}))' --split-input-file %s | FileCheck %s

// An enabled layer is in every build, so its colors and blocks go before
// colored hardware is lowered.  Disabled layers, and the list naming them,
// are left for a later run; enabling A renames A.B to A_B in the list too.
// CHECK-LABEL: firrtl.circuit "EnableOnly"
// CHECK-SAME:  disable_layers = [@A_B, @C]
// CHECK-NOT:   enable_layers
firrtl.circuit "EnableOnly" attributes {enable_layers = [@A], disable_layers = [@A::@B, @C]} {
  // CHECK-NOT: firrtl.layer @A bind
  // CHECK:     firrtl.layer @A_B bind
  // CHECK:     firrtl.layer @C bind
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  firrtl.layer @C bind {}
  // CHECK: firrtl.module @EnableOnly(in %i: !firrtl.uint<8>, in %j: !firrtl.colored<uint<8>, @A_B>, in %k: !firrtl.colored<uint<8>, @C>)
  firrtl.module @EnableOnly(in %i: !firrtl.colored<uint<8>, @A>,
                            in %j: !firrtl.colored<uint<8>, @A::@B>,
                            in %k: !firrtl.colored<uint<8>, @C>) {
    // CHECK-NEXT: %w = firrtl.wire : !firrtl.uint<8>
    // CHECK-NEXT: firrtl.layerblock @A_B {
    // CHECK-NEXT:   %x = firrtl.wire : !firrtl.uint<8>
    // CHECK-NEXT: }
    // CHECK-NEXT: firrtl.layerblock @C {
    // CHECK-NEXT:   %y = firrtl.wire : !firrtl.uint<8>
    // CHECK-NEXT: }
    firrtl.layerblock @A {
      %w = firrtl.wire : !firrtl.uint<8>
      firrtl.layerblock @A::@B {
        %x = firrtl.wire : !firrtl.uint<8>
      }
    }
    firrtl.layerblock @C {
      %y = firrtl.wire : !firrtl.uint<8>
    }
  }
}

// -----

// A default of enable reaches every layer the list does not disable, and a
// default of disable is left for the later run.
// CHECK-LABEL: firrtl.circuit "DefaultEnable"
// CHECK-SAME:  disable_layers = [@C]
firrtl.circuit "DefaultEnable" attributes {disable_layers = [@C], default_layer_specialization = #firrtl<layerspecialization enable>} {
  // CHECK-NOT: firrtl.layer @A bind
  // CHECK:     firrtl.layer @C bind
  firrtl.layer @A bind {}
  firrtl.layer @C bind {}
  // CHECK: firrtl.module @DefaultEnable(in %i: !firrtl.uint<8>, in %k: !firrtl.colored<uint<8>, @C>)
  firrtl.module @DefaultEnable(in %i: !firrtl.colored<uint<8>, @A>,
                               in %k: !firrtl.colored<uint<8>, @C>) {}
}

// -----

// CHECK-LABEL: firrtl.circuit "DefaultDisable"
// CHECK:       firrtl.layer @A bind
// CHECK:       firrtl.module @DefaultDisable(in %i: !firrtl.colored<uint<8>, @A>)
firrtl.circuit "DefaultDisable" attributes {default_layer_specialization = #firrtl<layerspecialization disable>} {
  firrtl.layer @A bind {}
  firrtl.module @DefaultDisable(in %i: !firrtl.colored<uint<8>, @A>) {}
}


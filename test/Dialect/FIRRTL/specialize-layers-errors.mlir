// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-specialize-layers))' -split-input-file -verify-diagnostics %s

// expected-error @below {{unknown layer @A}}
firrtl.circuit "Test" attributes {
  enable_layers = [@A]
} {
  firrtl.module @Test() {}
}

// -----

// expected-error @below {{unknown layer @A}}
firrtl.circuit "Test" attributes {
  disable_layers = [@A]
} {
  firrtl.module @Test() {}
}

// -----

// expected-error @below {{layer @A both enabled and disabled}}
firrtl.circuit "Test" attributes {
  enable_layers = [@A],
  disable_layers = [@A]
} {
  firrtl.layer @A bind { }
  firrtl.module @Test() {}
}

// -----

// A socket's colored data may be read anywhere until LowerColors places the
// reads.  Disabling the color before that has nowhere to put the reads.
firrtl.circuit "SocketReadBeforeLowerColors" attributes {disable_layers = [@A]} {
  firrtl.layer @A bind {}
  firrtl.module @SocketReadBeforeLowerColors() {
    // expected-error @below {{is colored with a disabled layer but its data is still read outside a layer block of that color; colored hardware must be lowered first}}
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.colored<uint<1>, @A>, !firrtl.socket<uint<1>, @A>
    %w = firrtl.wire : !firrtl.colored<uint<1>, @A>
    firrtl.matchingconnect %w, %cfg : !firrtl.colored<uint<1>, @A>
  }
}

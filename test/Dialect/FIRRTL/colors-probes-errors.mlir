// RUN: circt-opt --split-input-file --verify-diagnostics %s

// The layer parameter and the colors of the probed data must be comparable:
// they are two ways of saying when the probe exists, and a probe under two
// sibling layers exists in no build at all.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.layer @Debug bind {}
  firrtl.module @Test() {
    // expected-error @below {{probe layer @Debug is incomparable with the layer color @DV of the probed data}}
    %w = firrtl.wire : !firrtl.probe<colored<uint<8>, @DV>, @Debug>
  }
}

// -----

// Resolving a probe of colored hardware needs the layer.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    %r = firrtl.ref.send %w : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{ambient layers are insufficient to resolve reference}}
    // expected-note @below {{missing layer requirements: @DV}}
    %v = firrtl.ref.resolve %r : !firrtl.probe<colored<uint<8>, @DV>>
  }
}

// -----

// A write into colored hardware from an uncolored context would happen in
// builds where the hardware does not exist.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>) {
    %w, %wp = firrtl.wire forceable : !firrtl.colored<uint<8>, @DV>, !firrtl.rwprobe<colored<uint<8>, @DV>>
    %v = firrtl.constant 3 : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{has insufficient ambient layers to force its reference}}
    // expected-note @below {{missing layer requirements: @DV}}
    firrtl.ref.force %clock, %en, %wp, %v : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<colored<uint<8>, @DV>>, !firrtl.colored<uint<8>, @DV>
  }
}

// -----

// The same for the initial form.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(in %en: !firrtl.uint<1>) {
    %w, %wp = firrtl.wire forceable : !firrtl.colored<uint<8>, @DV>, !firrtl.rwprobe<colored<uint<8>, @DV>>
    %v = firrtl.constant 3 : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{has insufficient ambient layers to force its reference}}
    // expected-note @below {{missing layer requirements: @DV}}
    firrtl.ref.force_initial %en, %wp, %v : !firrtl.uint<1>, !firrtl.rwprobe<colored<uint<8>, @DV>>, !firrtl.colored<uint<8>, @DV>
  }
}

// -----

// Releasing colored hardware is a write as well.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>) {
    %w, %wp = firrtl.wire forceable : !firrtl.colored<uint<8>, @DV>, !firrtl.rwprobe<colored<uint<8>, @DV>>
    // expected-error @below {{has insufficient ambient layers to release its reference}}
    // expected-note @below {{missing layer requirements: @DV}}
    firrtl.ref.release %clock, %en, %wp : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<colored<uint<8>, @DV>>
  }
}

// -----

// An rwprobe of colored hardware must be spelled with the color: an uncolored
// handle would be a write into the layer from outside it.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    // expected-note @below {{target resolves here}}
    %w = firrtl.wire sym @w : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{has type mismatch: target resolves to '!firrtl.colored<uint<8>, @DV>' instead of expected '!firrtl.uint<8>'}}
    %p = firrtl.ref.rwprobe <@Test::@w> : !firrtl.rwprobe<uint<8>>
  }
}

// -----

// A cast may add color but may not launder it away.  A probe of colored data
// is the same type as a probe with the color in its layer, so it casts away
// exactly as that does: only where the layer is enabled anyway.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    %r = firrtl.ref.send %w : !firrtl.colored<uint<8>, @DV>
    firrtl.layerblock @DV {
      %ok = firrtl.ref.cast %r : (!firrtl.probe<colored<uint<8>, @DV>>) -> !firrtl.probe<uint<8>>
    }
    // expected-error @below {{cannot discard layer requirements of input reference}}
    // expected-note @below {{discarding layer requirements: @DV}}
    %s = firrtl.ref.cast %r : (!firrtl.probe<colored<uint<8>, @DV>>) -> !firrtl.probe<uint<8>>
  }
}

// -----

// A probe of colored hardware in a module port is a layer requirement on the
// extmodule that declares it.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  // expected-error @below {{'firrtl.extmodule' op references unknown layers}}
  // expected-note @below {{unknown layers: @DV}}
  firrtl.extmodule @Ext(out p: !firrtl.probe<colored<uint<8>, @DV>>)
  firrtl.module @Test() {}
}

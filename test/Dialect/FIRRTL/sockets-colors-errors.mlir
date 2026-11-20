// RUN: circt-opt %s -split-input-file -verify-diagnostics

// A drive may stand no deeper than its target.  This one is deeper than the
// color, so builds with @A on and @A::@B off have the socket and no driver.
firrtl.circuit "Top" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  firrtl.module @Top(in %p: !firrtl.uint<1>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    firrtl.layerblock @A {
      firrtl.layerblock @A::@B {
        // expected-error @below {{drives a socket from a context more gated than its color; the socket's obligation exists in builds where this drive does not}}
        // expected-note @below {{layers gating the drive but not the socket: @A::@B}}
        firrtl.drive %c, %p : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      }
    }
  }
}

// -----

// A drive in a sibling of its target's color stands where the target does
// not exist.
firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {}
  firrtl.module @Top(in %p: !firrtl.uint<1>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    firrtl.layerblock @B {
      // expected-error @below {{drives a socket from a context more gated than its color; the socket's obligation exists in builds where this drive does not}}
      // expected-note @below {{layers gating the drive but not the socket: @B}}
      firrtl.drive %c, %p : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    }
  }
}

// -----

// A colored socket's data is colored hardware, readable anywhere.  It may
// still not escape to an uncolored sink: the connect rule says so.
firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  // expected-note @below {{destination "irq_o" is declared here}}
  firrtl.module @Top(in %p: !firrtl.uint<1>, out %irq_o: !firrtl.uint<1>) {
    // expected-note @below {{source "cfg" is declared here}}
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.colored<uint<1>, @A>, !firrtl.socket<uint<1>, @A>
    firrtl.layerblock @A {
      firrtl.drive %cfg_cap, %p : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    }
    // expected-error @below {{connection loses layer color: source "cfg" is colored @A but destination "irq_o" is uncolored}}
    firrtl.connect %irq_o, %cfg : !firrtl.uint<1>, !firrtl.colored<uint<1>, @A>
  }
}

// -----

// The same escape through an expression: its result joins the color.
firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  // expected-note @below {{destination "irq_o" is declared here}}
  firrtl.module @Top(in %p: !firrtl.uint<1>, out %irq_o: !firrtl.uint<1>) {
    // expected-note @below {{the source reads "cfg", which is colored @A}}
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.colored<uint<1>, @A>, !firrtl.socket<uint<1>, @A>
    firrtl.layerblock @A {
      firrtl.drive %cfg_cap, %p : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    }
    %n = firrtl.not %cfg : (!firrtl.colored<uint<1>, @A>) -> !firrtl.colored<uint<1>, @A>
    // expected-error @below {{connection loses layer color: the source is colored @A but destination "irq_o" is uncolored}}
    firrtl.connect %irq_o, %n : !firrtl.uint<1>, !firrtl.colored<uint<1>, @A>
  }
}

// -----

// The same escape through a probe: probing colored data gives a colored
// probe, which an uncolored probe port may not carry.
firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  firrtl.module @Top(in %p: !firrtl.uint<1>, out %r: !firrtl.probe<uint<1>>) {
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.colored<uint<1>, @A>, !firrtl.socket<uint<1>, @A>
    firrtl.layerblock @A {
      firrtl.drive %cfg_cap, %p : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    }
    %probe = firrtl.ref.send %cfg : !firrtl.colored<uint<1>, @A>
    // expected-error @below {{cannot discard layer requirements of input reference}}
    // expected-note @below {{discarding layer requirements: @A}}
    %cast = firrtl.ref.cast %probe : (!firrtl.probe<colored<uint<1>, @A>>) -> !firrtl.probe<uint<1>>
    firrtl.ref.define %r, %cast : !firrtl.probe<uint<1>>
  }
}

// -----

// Data whose type has dropped the socket's color, the form LowerColors
// leaves, no longer says where it exists, so it may be read only where the
// color is enabled.
firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  firrtl.module @Top(in %p: !firrtl.uint<1>, out %irq_o: !firrtl.uint<1>) {
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    firrtl.layerblock @A {
      firrtl.drive %cfg_cap, %p : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    }
    // expected-error @below {{reads socket "cfg" outside its color; its data type does not carry the color, so it may be read only where the color is enabled}}
    // expected-note @below {{socket color not enabled at the read: @A}}
    firrtl.matchingconnect %irq_o, %cfg : !firrtl.uint<1>
  }
}

// -----

// Color rides the capability: a delegate may not re-color it.  Same
// element type, different color, rejected by SameTypeOperands.
firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {}
  firrtl.module @Top(out %cap: !firrtl.socket<uint<1>, @B>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    // expected-error @below {{op requires all operands to have the same type}}
    "firrtl.socket.delegate"(%cap, %c) : (!firrtl.socket<uint<1>, @B>, !firrtl.socket<uint<1>, @A>) -> ()
  }
}

// -----

// A socket declared deeper than the port's color.  Its target exists
// only under @A::@B, and the port would let the parent claim it under @A
// alone.  The delegate sits where the socket does, so the layer clause
// sees it.
firrtl.circuit "TooShallow" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  firrtl.module @TooShallow(out %cap: !firrtl.socket<uint<8>, @A>) {
    firrtl.layerblock @A {
      firrtl.layerblock @A::@B {
        %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A>
        // expected-error @below {{routes a socket capability from a context more gated than the obligation it carries}}
        // expected-note @below {{layers gating the delegate but not the obligation: @A::@B}}
        firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @A>
      }
    }
  }
}

// -----

// A socket's element color and its layer must lie on one path of the layer
// tree: the socket exists where both hold, and siblings have no join.
firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {}
  // expected-error @below {{socket layer @B is incomparable with the layer color of its element '!firrtl.colored<uint<1>, @A>'}}
  firrtl.module @Top(out %c: !firrtl.socket<colored<uint<1>, @A>, @B>) {
  }
}

// -----

// The data result is the element.
firrtl.circuit "Top" {
  firrtl.layer @S bind {}
  firrtl.module @Top() {
    // expected-error @below {{data type '!firrtl.uint<2>' is not the element type of its capability '!firrtl.socket<uint<1>, @S>'}}
    %v, %c = firrtl.socket : !firrtl.uint<2>, !firrtl.socket<uint<1>, @S>
  }
}

// -----

// The data result is the element, so it carries the socket's color or none.
firrtl.circuit "Top" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  firrtl.module @Top() {
    // expected-error @below {{data type '!firrtl.colored<uint<1>, @A>' carries a color other than its capability's '!firrtl.socket<uint<1>, @A::@B>'}}
    %v, %c = firrtl.socket : !firrtl.colored<uint<1>, @A>, !firrtl.socket<uint<1>, @A::@B>
  }
}

// -----

// The data a drive supplies may be colored, but no deeper than where the
// socket's target exists.
firrtl.circuit "Top" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  firrtl.module @Top(in %p: !firrtl.colored<uint<1>, @A::@B>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    firrtl.layerblock @A {
      // expected-error @below {{drives a socket with data colored deeper than where the socket's target exists}}
      // expected-note @below {{data colors the target does not exist under: @A::@B}}
      firrtl.drive %c, %p : !firrtl.colored<uint<1>, @A::@B>, !firrtl.socket<uint<1>, @A>
    }
  }
}

// -----

// A socket's color names a layer, and an undeclared one is an error, as it
// is for a probe.
firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  firrtl.module @Top() {
    // expected-error @below {{'firrtl.socket' op is associated with layer '@Q', but this layer was not defined}}
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @Q>
  }
}

// -----

firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  // expected-error @below {{socket port 'cap' is associated with layer '@Q', but this layer was not defined}}
  firrtl.module @Top(out %cap: !firrtl.socket<uint<1>, @Q>) {}
}

// -----

// Nor may a drive stand shallower than its target: lowering reads its
// position as where the target exists.
firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  firrtl.module @Top(in %p: !firrtl.uint<1>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    // expected-error @below {{drives a socket from a context less gated than its color; a drive stands where the socket's target exists}}
    // expected-note @below {{layers gating the socket but not the drive: @A}}
    firrtl.drive %c, %p : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
  }
}

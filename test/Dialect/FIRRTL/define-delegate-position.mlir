// RUN: circt-opt %s -split-input-file -verify-diagnostics

// `ref.define` and `socket.delegate` are both writes of a reference into a
// sink, so both take the same position rule: the statement may stand no
// deeper than where its destination exists.  A delegate also routes an
// obligation, so its destination must exist exactly where its source's
// target does; a define's destination may see less.  Each case below is a
// define and a delegate side by side.

// Shallower than the destination: both accepted.
firrtl.circuit "Shallower" {
  firrtl.layer @A bind {}
  firrtl.module private @Child(out %p: !firrtl.probe<uint<1>, @A>,
                               out %c: !firrtl.socket<uint<1>, @A>) {
    firrtl.layerblock @A {
      %w = firrtl.wire : !firrtl.uint<1>
      %s = firrtl.ref.send %w : !firrtl.uint<1>
      %sc = firrtl.ref.cast %s : (!firrtl.probe<uint<1>>) -> !firrtl.probe<uint<1>, @A>
      firrtl.ref.define %p, %sc : !firrtl.probe<uint<1>, @A>
      %v, %v_cap = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      firrtl.socket.delegate %c, %v_cap : !firrtl.socket<uint<1>, @A>
    }
  }
  firrtl.module @Shallower(out %p: !firrtl.probe<uint<1>, @A>,
                           out %c: !firrtl.socket<uint<1>, @A>) {
    %child_p, %child_c = firrtl.instance child @Child(out p: !firrtl.probe<uint<1>, @A>, out c: !firrtl.socket<uint<1>, @A>)
    firrtl.ref.define %p, %child_p : !firrtl.probe<uint<1>, @A>
    firrtl.socket.delegate %c, %child_c : !firrtl.socket<uint<1>, @A>
  }
}

// -----

// Deeper than the destination: the define is rejected.
firrtl.circuit "DeeperDefine" {
  firrtl.layer @A bind {}
  firrtl.module @DeeperDefine(out %p: !firrtl.probe<uint<1>>) {
    firrtl.layerblock @A {
      %w = firrtl.wire : !firrtl.uint<1>
      %s = firrtl.ref.send %w : !firrtl.uint<1>
      // expected-error @below {{has more layer requirements than destination}}
      // expected-note @below {{additional layers required: @A}}
      firrtl.ref.define %p, %s : !firrtl.probe<uint<1>>
    }
  }
}

// -----

// Deeper than the destination: the delegate is rejected.
firrtl.circuit "DeeperDelegate" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  firrtl.module @DeeperDelegate(out %c: !firrtl.socket<uint<1>, @A>) {
    firrtl.layerblock @A {
      firrtl.layerblock @A::@B {
        %v, %v_cap = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
        // expected-error @below {{routes a socket capability from a context more gated than the obligation it carries}}
        // expected-note @below {{layers gating the delegate but not the obligation: @A::@B}}
        firrtl.socket.delegate %c, %v_cap : !firrtl.socket<uint<1>, @A>
      }
    }
  }
}

// -----

// A layer the module enables is where both stand, and where both
// destinations exist: both accepted.
firrtl.circuit "Enabled" {
  firrtl.layer @A bind {}
  firrtl.module private @Child(out %p: !firrtl.probe<uint<1>>,
                               out %c: !firrtl.socket<uint<1>, @A>) attributes {layers = [@A]} {
    %w = firrtl.wire : !firrtl.uint<1>
    %s = firrtl.ref.send %w : !firrtl.uint<1>
    firrtl.ref.define %p, %s : !firrtl.probe<uint<1>>
    %v, %v_cap = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    firrtl.socket.delegate %c, %v_cap : !firrtl.socket<uint<1>, @A>
  }
  firrtl.module @Enabled() {
    firrtl.layerblock @A {
      %child_p, %child_c = firrtl.instance child {layers = [@A]} @Child(out p: !firrtl.probe<uint<1>>, out c: !firrtl.socket<uint<1>, @A>)
    }
  }
}

// -----

// A hop declared deeper than its source: a probe may be seen in fewer
// builds than it exists in, so the define is accepted.
firrtl.circuit "HopDefine" {
  firrtl.layer @A bind {}
  firrtl.module @HopDefine() {
    %w = firrtl.wire : !firrtl.uint<1>
    %s = firrtl.ref.send %w : !firrtl.uint<1>
    firrtl.layerblock @A {
      %hop = firrtl.wire : !firrtl.probe<uint<1>>
      firrtl.ref.define %hop, %s : !firrtl.probe<uint<1>>
    }
  }
}

// -----

// The same hop for a socket: the target would go undriven in a build
// without @A::@B, so the delegate is rejected.
firrtl.circuit "HopDelegate" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  firrtl.module @HopDelegate() {
    %v, %v_cap = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    firrtl.layerblock @A {
      firrtl.layerblock @A::@B {
        %hop = firrtl.wire : !firrtl.socket<uint<1>, @A>
        // expected-error @below {{routes a socket capability into a destination more gated than its target}}
        // expected-note @below {{layers gating the destination but not the target: @A::@B}}
        firrtl.socket.delegate %hop, %v_cap : !firrtl.socket<uint<1>, @A>
      }
    }
  }
}

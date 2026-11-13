// RUN: circt-opt --firrtl-lower-xmr --split-input-file %s | FileCheck %s

// Colored sockets lower here, not in LowerSockets: their target must not
// exist in builds where the layer is off, and a path into that layer's
// collateral is the only shape that says so.  The machinery is the
// probe machinery run backwards -- the socket declaration is the send,
// the drive is the resolve -- so what follows is lowerXMR.mlir mirrored.

// The cross-module case, and the reason this pass owns colored sockets:
// the target lands in the child's collateral, the claim in the parent's,
// and only a path joins them.  Nothing but the path survives in the
// design: no data port on the child, no residue in the parent.
// CHECK-LABEL: firrtl.circuit "XModule"
firrtl.circuit "XModule" {
  // CHECK: hw.hierpath private @[[PATH:[a-zA-Z0-9_]+]] [@XModule::@[[INST:[a-zA-Z0-9_]+]], @Child::@[[WIRE:[a-zA-Z0-9_]+]]]
  firrtl.layer @Test bind {}
  // CHECK: firrtl.module @Child()
  firrtl.module @Child(out %cap: !firrtl.socket<uint<8>, @Test>) {
    // The socket becomes a wire INSIDE the layer block, not beside it:
    // that is the whole difference from a data port.
    // CHECK-NEXT: firrtl.layerblock @Test
    // CHECK-NEXT: %cfg = firrtl.wire sym @[[WIRE]] interesting_name {firrtl.xmr_driven} : !firrtl.uint<8>
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @Test>
    firrtl.layerblock @Test {
      // CHECK-NEXT: firrtl.node interesting_name %cfg
      %n = firrtl.node interesting_name %cfg : !firrtl.uint<8>
    }
  }
  // CHECK: firrtl.module @XModule
  firrtl.module @XModule(in %v: !firrtl.uint<8>) {
    // CHECK-NEXT: firrtl.instance child sym @[[INST]] @Child()
    %child_cap = firrtl.instance child @Child(out cap: !firrtl.socket<uint<8>, @Test>)
    firrtl.layerblock @Test {
      // CHECK: firrtl.xmr.assign @[[PATH]], %v : !firrtl.uint<8>
      firrtl.drive %child_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    }
  }
}

// -----

// A wire hop between the two ends is pure aliasing, exactly as a
// ref.define chain is: the path is unchanged by how many modules the
// capability was handed through.
// CHECK-LABEL: firrtl.circuit "Chain"
firrtl.circuit "Chain" {
  // CHECK: hw.hierpath private @[[PATH:[a-zA-Z0-9_]+]] [@Chain::@[[MID:[a-zA-Z0-9_]+]], @Mid::@[[LEAF:[a-zA-Z0-9_]+]], @Leaf::@[[WIRE:[a-zA-Z0-9_]+]]]
  firrtl.layer @Test bind {}
  firrtl.module @Leaf(out %cap: !firrtl.socket<uint<8>, @Test>) {
    // CHECK: %cfg = firrtl.wire sym @[[WIRE]] interesting_name
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @Test>
    firrtl.layerblock @Test {
      %n = firrtl.node interesting_name %cfg : !firrtl.uint<8>
    }
  }
  // CHECK: firrtl.module @Mid()
  firrtl.module @Mid(out %cap: !firrtl.socket<uint<8>, @Test>) {
    // CHECK-NEXT: firrtl.instance leaf sym @[[LEAF]] @Leaf()
    // CHECK-NEXT: }
    %leaf_cap = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<8>, @Test>)
    firrtl.socket.delegate %cap, %leaf_cap : !firrtl.socket<uint<8>, @Test>
  }
  // CHECK: firrtl.module @Chain
  firrtl.module @Chain(in %v: !firrtl.uint<8>) {
    // CHECK-NEXT: firrtl.instance mid sym @[[MID]] @Mid()
    %mid_cap = firrtl.instance mid @Mid(out cap: !firrtl.socket<uint<8>, @Test>)
    firrtl.layerblock @Test {
      // CHECK: firrtl.xmr.assign @[[PATH]], %v : !firrtl.uint<8>
      firrtl.drive %mid_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    }
  }
}

// -----

// A zero-width target is no target: nothing is minted and the claim is
// dropped, the same trade lowerXMR.mlir makes for a zero-width probe.
// CHECK-LABEL: firrtl.circuit "ZeroWidth"
firrtl.circuit "ZeroWidth" {
  // CHECK-NOT: hw.hierpath
  firrtl.layer @Test bind {}
  // CHECK: firrtl.module @Child()
  firrtl.module @Child(out %cap: !firrtl.socket<uint<0>, @Test>) {
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<0>, !firrtl.socket<uint<0>, @Test>
    firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<0>, @Test>
    firrtl.layerblock @Test {
      %n = firrtl.node interesting_name %cfg : !firrtl.uint<0>
    }
  }
  // CHECK: firrtl.module @ZeroWidth
  firrtl.module @ZeroWidth(in %v: !firrtl.uint<0>) {
    // CHECK-NOT: firrtl.xmr.assign
    %child_cap = firrtl.instance child @Child(out cap: !firrtl.socket<uint<0>, @Test>)
    firrtl.layerblock @Test {
      firrtl.drive %child_cap, %v : !firrtl.uint<0>, !firrtl.socket<uint<0>, @Test>
    }
  }
}

// -----

// A clock target is a target like any other; the read side already
// handles the SV-level width question, and the write side inherits it.
// CHECK-LABEL: firrtl.circuit "ClockTarget"
firrtl.circuit "ClockTarget" {
  // CHECK: hw.hierpath private @[[PATH:[a-zA-Z0-9_]+]] [@ClockTarget::@[[INST:[a-zA-Z0-9_]+]], @Child::@[[WIRE:[a-zA-Z0-9_]+]]]
  firrtl.layer @Test bind {}
  firrtl.module @Child(out %cap: !firrtl.socket<clock, @Test>) {
    // CHECK: %clk = firrtl.wire sym @[[WIRE]] interesting_name {firrtl.xmr_driven} : !firrtl.clock
    %clk, %clk_cap = firrtl.socket interesting_name : !firrtl.clock, !firrtl.socket<clock, @Test>
    firrtl.socket.delegate %cap, %clk_cap : !firrtl.socket<clock, @Test>
    firrtl.layerblock @Test {
      %n = firrtl.node interesting_name %clk : !firrtl.clock
    }
  }
  // CHECK: firrtl.module @ClockTarget
  firrtl.module @ClockTarget(in %v: !firrtl.clock) {
    %child_cap = firrtl.instance child @Child(out cap: !firrtl.socket<clock, @Test>)
    firrtl.layerblock @Test {
      // CHECK: firrtl.xmr.assign @[[PATH]], %v : !firrtl.clock
      firrtl.drive %child_cap, %v : !firrtl.clock, !firrtl.socket<clock, @Test>
    }
  }
}

// -----

// Nothing reads the target, so no block confines it, but the claim still
// needs somewhere to land that the disabled build is not: the block is
// minted along with the wire.
// CHECK-LABEL: firrtl.circuit "NoReader"
firrtl.circuit "NoReader" {
  firrtl.layer @Test bind {}
  // CHECK: firrtl.module @Child()
  firrtl.module @Child(out %cap: !firrtl.socket<uint<8>, @Test>) {
    // CHECK-NEXT: firrtl.layerblock @Test
    // CHECK-NEXT: firrtl.wire sym
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @Test>
  }
  firrtl.module @NoReader(in %v: !firrtl.uint<8>) {
    %child_cap = firrtl.instance child @Child(out cap: !firrtl.socket<uint<8>, @Test>)
    firrtl.layerblock @Test {
      // CHECK: firrtl.xmr.assign
      firrtl.drive %child_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    }
  }
}

// -----

// A socket declared in a layer block of its color already sits where its
// target belongs.  Nothing reads it, so the target has no reader to pick a
// block, and a new block of the same layer would nest the layer in
// itself.  The target goes in the block the socket is in.
// CHECK-LABEL: firrtl.circuit "DeclaredInBlock"
firrtl.circuit "DeclaredInBlock" {
  // CHECK: hw.hierpath private @[[PATH:[a-zA-Z0-9_]+]] [@DeclaredInBlock::@[[INST:[a-zA-Z0-9_]+]], @Child::@[[WIRE:[a-zA-Z0-9_]+]]]
  firrtl.layer @Test bind {}
  // CHECK: firrtl.module private @Child()
  firrtl.module private @Child(out %cap: !firrtl.socket<uint<8>, @Test>) {
    // CHECK-NEXT: firrtl.layerblock @Test {
    // CHECK-NEXT:   %cfg = firrtl.wire sym @[[WIRE]] interesting_name {firrtl.xmr_driven} : !firrtl.uint<8>
    // CHECK-NEXT: }
    firrtl.layerblock @Test {
      %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
      firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @Test>
    }
  }
  // CHECK: firrtl.module @DeclaredInBlock
  firrtl.module @DeclaredInBlock(in %v: !firrtl.uint<8>) {
    %c_cap = firrtl.instance c @Child(out cap: !firrtl.socket<uint<8>, @Test>)
    firrtl.layerblock @Test {
      // CHECK: firrtl.xmr.assign @[[PATH]], %v
      firrtl.drive %c_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    }
  }
}

// -----

// A socket-typed wire relays a capability, as the Inliner leaves for an
// inlined socket port.  The delegate into it unifies it with the socket,
// the drive on it resolves to the socket's target, and the wire itself
// goes, as a probe-typed wire does.
// CHECK-LABEL: firrtl.circuit "WireHop"
firrtl.circuit "WireHop" {
  // CHECK: hw.hierpath private @[[PATH:[a-zA-Z0-9_]+]] [@WireHop::@[[WIRE:[a-zA-Z0-9_]+]]]
  firrtl.layer @A bind {}
  // CHECK: firrtl.module @WireHop
  firrtl.module @WireHop(in %v: !firrtl.uint<8>) {
    // CHECK-NOT: !firrtl.socket
    %w = firrtl.wire : !firrtl.socket<uint<8>, @A>
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A>
    firrtl.socket.delegate %w, %cfg_cap : !firrtl.socket<uint<8>, @A>
    firrtl.layerblock @A {
      // CHECK: %cfg = firrtl.wire sym @[[WIRE]] interesting_name {firrtl.xmr_driven}
      %n = firrtl.node interesting_name %cfg : !firrtl.uint<8>
      // CHECK: firrtl.xmr.assign @[[PATH]], %v
      firrtl.drive %w, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A>
    }
  }
}

// -----

// Nothing reads a target colored with a nested layer, so it gets blocks of
// its own: the parent layer's, and the nested layer's inside it.  A nested
// layer's block alone at module level is invalid.
// CHECK-LABEL: firrtl.circuit "NestedUnread"
firrtl.circuit "NestedUnread" {
  firrtl.layer @X bind {
    firrtl.layer @Y bind {}
  }
  // CHECK: firrtl.module private @Child()
  firrtl.module private @Child(out %cap: !firrtl.socket<uint<8>, @X::@Y>) {
    // CHECK-NEXT: firrtl.layerblock @X {
    // CHECK-NEXT:   firrtl.layerblock @X::@Y {
    // CHECK-NEXT:     %cfg = firrtl.wire sym @{{.+}} interesting_name {firrtl.xmr_driven} : !firrtl.uint<8>
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @X::@Y>
    firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @X::@Y>
  }
  firrtl.module @NestedUnread(in %v: !firrtl.uint<8>) {
    %c_cap = firrtl.instance c @Child(out cap: !firrtl.socket<uint<8>, @X::@Y>)
    firrtl.layerblock @X {
      firrtl.layerblock @X::@Y {
        firrtl.drive %c_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @X::@Y>
      }
    }
  }
}

// -----

// A module that enables a socket's color exists only where the color does,
// so the target needs no block: it stands where the socket does, and a read
// at module level reads it.
// CHECK-LABEL: firrtl.circuit "EnabledInPlace"
firrtl.circuit "EnabledInPlace" {
  firrtl.layer @A bind {}
  // CHECK: firrtl.module private @Child(in %clock: !firrtl.clock)
  firrtl.module private @Child(in %clock: !firrtl.clock, out %cap: !firrtl.socket<uint<8>, @A>) attributes {layers = [@A]} {
    // CHECK-NEXT: %cfg = firrtl.wire sym @{{.+}} interesting_name {firrtl.xmr_driven} : !firrtl.uint<8>
    // CHECK-NOT:  firrtl.layerblock
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A>
    firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @A>
    %en = firrtl.constant 1 : !firrtl.uint<1>
    // CHECK: firrtl.printf %clock, %{{.+}}, "cfg = %d" (%cfg)
    firrtl.printf %clock, %en, "cfg = %d" (%cfg) : !firrtl.clock, !firrtl.uint<1>, !firrtl.uint<8>
  }
  firrtl.module @EnabledInPlace(in %clock: !firrtl.clock, in %v: !firrtl.uint<8>) {
    firrtl.layerblock @A {
      %c_clock, %c_cap = firrtl.instance c {layers = [@A]} @Child(in clock: !firrtl.clock, out cap: !firrtl.socket<uint<8>, @A>)
      firrtl.matchingconnect %c_clock, %clock : !firrtl.clock
      firrtl.drive %c_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A>
    }
  }
}

// -----

// A socket colored @X but declared in a block of @X::@Y exists only where
// @X::@Y does.  Its target goes in that block, not in an outer block of the
// type's color, where it would outlive the socket.
// CHECK-LABEL: firrtl.circuit "DeeperBlock"
firrtl.circuit "DeeperBlock" {
  firrtl.layer @X bind {
    firrtl.layer @Y bind {}
  }
  firrtl.module @DeeperBlock(in %v: !firrtl.uint<3>) {
    // CHECK: firrtl.layerblock @X {
    // CHECK-NEXT: firrtl.layerblock @X::@Y {
    // CHECK-NEXT:   %sk1 = firrtl.wire sym @{{.+}} {firrtl.xmr_driven} : !firrtl.uint<3>
    firrtl.layerblock @X {
      firrtl.layerblock @X::@Y {
        %sk1, %sk1_cap = firrtl.socket : !firrtl.uint<3>, !firrtl.socket<uint<3>, @X>
        // CHECK: firrtl.xmr.assign
        firrtl.drive %sk1_cap, %v : !firrtl.uint<3>, !firrtl.socket<uint<3>, @X>
        %n = firrtl.node interesting_name %sk1 : !firrtl.uint<3>
      }
    }
  }
}

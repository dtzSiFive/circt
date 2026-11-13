// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-imconstprop))' %s | FileCheck %s

// Standalone ordering: IMConstProp does not model the capability edge, so it
// leaves the socket's data result and everything downstream alone rather than
// folding a wrong constant.  Safe-but-dumb, not silently wrong: a socket's
// destination is overdefined, so nothing is replaced and no connect into it
// is dropped.
//
// This is an untaught edge, not a design boundary.  `drive` and
// `socket.delegate` both carry FConnectLike and do reach visitConnectLike;
// the pass declines them there because a socket COUNTER-FLOWS -- the delegate
// routes the obligation src->dest while the value it demands travels
// dest->src -- so the trait's usual src->dest reading would propagate
// backwards.  Teaching this pass sockets means modeling the reversed edge
// plus a socket-decl cap->data rule, not widening a type test.

// CHECK-LABEL: firrtl.circuit "Top"
firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  // CHECK: firrtl.module private @Leaf
  firrtl.module private @Leaf(out %cap: !firrtl.socket<uint<8>, @A>, out %q: !firrtl.colored<uint<8>, @A>) {
    firrtl.layerblock @A {
      // CHECK: firrtl.socket
      %d, %c = firrtl.socket : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A>
      firrtl.socket.delegate %cap, %c : !firrtl.socket<uint<8>, @A>
      // CHECK: firrtl.connect %q, %d
      firrtl.connect %q, %d : !firrtl.colored<uint<8>, @A>, !firrtl.uint<8>
    }
  }
  // CHECK: firrtl.module @Top
  firrtl.module @Top(out %q: !firrtl.colored<uint<8>, @A>) {
    %leaf_cap, %leaf_q = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<8>, @A>, out q: !firrtl.colored<uint<8>, @A>)
    %c5_ui8 = firrtl.constant 5 : !firrtl.uint<8>
    firrtl.layerblock @A {
      // CHECK: firrtl.drive %leaf_cap, %c5_ui8
      firrtl.drive %leaf_cap, %c5_ui8 : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A>
    }
    // The port is not folded to the constant 5: IMConstProp cannot see
    // through the capability chain, so it stays an ordinary connect.
    // CHECK: firrtl.matchingconnect %q, %leaf_q
    firrtl.matchingconnect %q, %leaf_q : !firrtl.colored<uint<8>, @A>
  }
}

// A socket-typed wire, as the Inliner leaves for an inlined socket port.
// The rewrite drops a connect into a wire whose lattice is not
// overdefined; a socket's delegate and drive must survive it, or the
// socket is left with no driver.
// CHECK-LABEL: firrtl.circuit "InlinedPort"
firrtl.circuit "InlinedPort" {
  firrtl.layer @A bind {}
  // CHECK: firrtl.module @InlinedPort
  firrtl.module @InlinedPort(in %v: !firrtl.uint<8>) {
    // CHECK-NEXT: %leaf_cap = firrtl.wire
    %leaf_cap = firrtl.wire : !firrtl.socket<uint<8>, @A>
    // CHECK-NEXT: %leaf_cfg, %leaf_cfg_cap = firrtl.socket
    %leaf_cfg, %leaf_cfg_cap = firrtl.socket : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A>
    // CHECK-NEXT: firrtl.socket.delegate %leaf_cap, %leaf_cfg_cap
    firrtl.socket.delegate %leaf_cap, %leaf_cfg_cap : !firrtl.socket<uint<8>, @A>
    firrtl.layerblock @A {
      %n = firrtl.node interesting_name %leaf_cfg : !firrtl.uint<8>
      // CHECK: firrtl.drive %leaf_cap, %v
      firrtl.drive %leaf_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A>
    }
  }
}

// A socket-typed wire whose only arrival is an instance's capability: no
// value ever reaches this pass from the instance's port, so nothing visits
// the delegate into the wire.  It must survive anyway.
// CHECK-LABEL: firrtl.circuit "HopFromInstance"
firrtl.circuit "HopFromInstance" {
  firrtl.layer @A bind {}
  firrtl.module private @Leaf(in %clock: !firrtl.clock, out %cap: !firrtl.socket<uint<8>, @A>) {
    %cfg, %cfg_cap = firrtl.socket : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A>
    firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @A>
    firrtl.layerblock @A {
      %en = firrtl.constant 1 : !firrtl.uint<1>
      firrtl.printf %clock, %en, "x %d" (%cfg) : !firrtl.clock, !firrtl.uint<1>, !firrtl.uint<8>
    }
  }
  // CHECK: firrtl.module @HopFromInstance
  firrtl.module @HopFromInstance(in %clock: !firrtl.clock, out %cap: !firrtl.socket<uint<8>, @A>) {
    %leaf_clock, %leaf_cap = firrtl.instance leaf @Leaf(in clock: !firrtl.clock, out cap: !firrtl.socket<uint<8>, @A>)
    firrtl.matchingconnect %leaf_clock, %clock : !firrtl.clock
    firrtl.layerblock @A {
      %h = firrtl.wire : !firrtl.socket<uint<8>, @A>
      // CHECK: firrtl.socket.delegate %h, %leaf_cap
      firrtl.socket.delegate %h, %leaf_cap : !firrtl.socket<uint<8>, @A>
      // CHECK: firrtl.socket.delegate %cap, %h
      firrtl.socket.delegate %cap, %h : !firrtl.socket<uint<8>, @A>
    }
  }
}

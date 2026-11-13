// RUN: circt-opt %s -split-input-file --pass-pipeline='builtin.module(firrtl.circuit(firrtl.module(firrtl-check-socket-coverage)))' -verify-diagnostics
// Negative battery: each case carries its reject-reason (RFC section 8:
// the suite doubles as the contract).

// Exactly-once, zero side: a declared socket that is neither driven nor
// exported (init-error class).
firrtl.circuit "Undriven" {
  firrtl.layer @S bind {}
  firrtl.module @Undriven() {
    // expected-error @below {{socket is neither driven nor exported; sockets have no default}}
    // expected-note @below {{the socket is colored @S; its drive belongs in a matching layer block}}
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
  }
}

// -----

// Exactly-once, zero side: an instance-held obligation left unconsumed.
firrtl.circuit "UndrivenInstance" {
  firrtl.layer @S bind {}
  firrtl.module @Leaf(out %cap: !firrtl.socket<uint<1>, @S>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    firrtl.socket.delegate %cap, %c : !firrtl.socket<uint<1>, @S>
  }
  firrtl.module @UndrivenInstance() {
    // expected-error @below {{socket is neither driven nor exported; sockets have no default}}
    // expected-note @below {{the socket is colored @S; its drive belongs in a matching layer block}}
    // expected-note @below {{socket capability enters through port "cap" of instance "leaf"}}
    %leaf_cap = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<1>, @S>)
  }
}

// -----

// Exactly-once, two side (linearity class): a socket both driven twice.
firrtl.circuit "DoubleDrive" {
  firrtl.layer @S bind {}
  firrtl.module @DoubleDrive(in %a: !firrtl.uint<1>, in %b: !firrtl.uint<1>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    firrtl.layerblock @S {
      // expected-note @below {{first consumption here}}
      firrtl.drive %c, %a : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
    firrtl.layerblock @S {
      // expected-error @below {{socket capability is affine; second consumption here}}
      firrtl.drive %c, %b : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
  }
}

// -----

// Exactly-once, two side: driven and also exported.
firrtl.circuit "DriveAndExport" {
  firrtl.layer @S bind {}
  firrtl.module @DriveAndExport(in %a: !firrtl.uint<1>,
                                out %cap_port: !firrtl.socket<uint<1>, @S>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    // expected-note @below {{first consumption here}}
    firrtl.socket.delegate %cap_port, %c : !firrtl.socket<uint<1>, @S>
    firrtl.layerblock @S {
      // expected-error @below {{socket capability is affine; second consumption here}}
      firrtl.drive %c, %a : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
  }
}

// -----

// Delegation chain that drops the handle: the output socket port is never
// defined-to from inside.
firrtl.circuit "DroppedHandle" {
  firrtl.layer @S bind {}
  firrtl.module @Leaf(out %cap: !firrtl.socket<uint<1>, @S>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    firrtl.socket.delegate %cap, %c : !firrtl.socket<uint<1>, @S>
  }
  // The instance obligation is dropped AND the port is a hole.
  // expected-error @below {{socket output port is never defined; the obligation chain has a hole}}
  firrtl.module @DroppedHandle(out %cap_port: !firrtl.socket<uint<1>, @S>) {
    // expected-error @below {{socket is neither driven nor exported; sockets have no default}}
    // expected-note @below {{the socket is colored @S; its drive belongs in a matching layer block}}
    // expected-note @below {{socket capability enters through port "cap" of instance "leaf"}}
    %leaf_cap = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<1>, @S>)
  }
}

// -----

// Driving an output socket port from inside: no capability is held for it;
// the exported obligation belongs to the parent. The undefined-port hole is
// diagnosed alongside.
firrtl.circuit "DriveOwnPort" {
  firrtl.layer @S bind {}
  // expected-error @below {{socket output port is never defined; the obligation chain has a hole}}
  firrtl.module @DriveOwnPort(in %x: !firrtl.uint<1>, out %cap_port: !firrtl.socket<uint<1>, @S>) {
    firrtl.layerblock @S {
      // expected-error @below {{consumes a socket capability this module does not hold; capabilities are held only as a socket declaration's cap result or a socket-typed instance result}}
      firrtl.drive %cap_port, %x : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
  }
}

// -----

// A socket-typed wire is a delegation hop: it must receive a capability
// (a define into it) before it can hold one at all.  Zero arrivals is the
// wire's own init-error class, distinct from an undriven decl or
// instance: the wire has nothing to relay, so its drive is also a claim
// on a capability this module does not hold.
firrtl.circuit "UndefinedWire" {
  firrtl.layer @S bind {}
  firrtl.module @UndefinedWire(in %x: !firrtl.uint<1>) {
    // expected-error @below {{socket wire has no capability routed into it; wires have no default}}
    %w = firrtl.wire : !firrtl.socket<uint<1>, @S>
    firrtl.layerblock @S {
      // expected-error @below {{consumes a socket capability this module does not hold; capabilities are held only as a socket declaration's cap result or a socket-typed instance result}}
      firrtl.drive %w, %x : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
  }
}

// -----

// Runtime-conditional routing of a capability is unsatisfiable.
firrtl.circuit "ConditionalRoute" {
  firrtl.layer @S bind {}
  firrtl.module @Leaf(out %cap: !firrtl.socket<uint<1>, @S>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    firrtl.socket.delegate %cap, %c : !firrtl.socket<uint<1>, @S>
  }
  firrtl.module @ConditionalRoute(in %p: !firrtl.uint<1>,
                                  out %cap_port: !firrtl.socket<uint<1>, @S>) {
    %leaf_cap = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<1>, @S>)
    firrtl.when %p : !firrtl.uint<1> {
      // expected-error @below {{routes a socket capability conditionally; an obligation that flows only under a condition leaves the socket undriven otherwise}}
      firrtl.socket.delegate %cap_port, %leaf_cap : !firrtl.socket<uint<1>, @S>
    }
  }
}

// -----

// Counting alone balances on a delegation cycle: every member wire has
// exactly one arrival and is consumed exactly once, yet no capability was
// ever minted.  Rootedness is its own clause: the arrival chain must
// terminate at a socket declaration or an instance.
firrtl.circuit "DelegationCycle" {
  firrtl.layer @S bind {}
  firrtl.module @DelegationCycle() {
    // expected-error @below {{socket wire's capability arrives only from a delegation cycle; a capability must originate at a socket declaration or an instance}}
    %w1 = firrtl.wire : !firrtl.socket<uint<1>, @S>
    %w2 = firrtl.wire : !firrtl.socket<uint<1>, @S>
    // expected-note @below {{capability circulates through this delegate}}
    firrtl.socket.delegate %w1, %w2 : !firrtl.socket<uint<1>, @S>
    // expected-note @below {{capability circulates through this delegate}}
    firrtl.socket.delegate %w2, %w1 : !firrtl.socket<uint<1>, @S>
  }
}

// -----

// The degenerate one-wire cycle: a wire delegated to itself.  The wire's
// duplex flow makes the self-delegate legal to the op verifier, and the
// exactly-once counts balance (one arrival, one consumption); only
// rootedness rejects it.
firrtl.circuit "SelfDelegate" {
  firrtl.layer @S bind {}
  firrtl.module @SelfDelegate() {
    // expected-error @below {{socket wire's capability arrives only from a delegation cycle; a capability must originate at a socket declaration or an instance}}
    %w = firrtl.wire : !firrtl.socket<uint<1>, @S>
    // expected-note @below {{capability circulates through this delegate}}
    firrtl.socket.delegate %w, %w : !firrtl.socket<uint<1>, @S>
  }
}


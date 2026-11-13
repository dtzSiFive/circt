// RUN: circt-opt %s -split-input-file -verify-diagnostics

// Socket element type must be a ground type: no bundles.
firrtl.circuit "Top" {
  firrtl.layer @S bind {}
  firrtl.module @Top() {
    // expected-error @below {{socket element type must be a ground type; sockets do not carry aggregates}}
    %v, %c = firrtl.socket : !firrtl.bundle<a: uint<1>>, !firrtl.socket<bundle<a: uint<1>>, @S>
  }
}

// -----

// Socket element type must be a ground type: no vectors.
firrtl.circuit "Top" {
  firrtl.layer @S bind {}
  firrtl.module @Top() {
    // expected-error @below {{socket element type must be a ground type; sockets do not carry aggregates}}
    %v, %c = firrtl.socket : !firrtl.vector<uint<1>, 2>, !firrtl.socket<vector<uint<1>, 2>, @S>
  }
}

// -----

// A socket declaration is structure: illegal under a `when`.
firrtl.circuit "Top" {
  firrtl.layer @S bind {}
  firrtl.module @Top(in %p: !firrtl.uint<1>) {
    firrtl.when %p : !firrtl.uint<1> {
      // expected-error @below {{a socket declaration is structure, not a conditional entity; it must be declared in the module body or a layer block, not under a when or match}}
      %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
  }
}

// -----

// Drive is unconditional structure: illegal under a `when`.
firrtl.circuit "Top" {
  firrtl.layer @S bind {}
  firrtl.module @Top(in %p: !firrtl.uint<1>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    firrtl.when %p : !firrtl.uint<1> {
      firrtl.layerblock @S {
        // expected-error @below {{drive is unconditional structure; conditionality enters through the driven value, not the drive statement; it must be declared directly in the module body or in a layer block, not under a when or match}}
        firrtl.drive %c, %p : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
      }
    }
  }
}

// -----

// A drive's source type equals the element type.  A width mismatch is
// rejected -- a socket has exactly one driver, so there is no multi-driver
// join to justify implicit widening.
firrtl.circuit "Top" {
  firrtl.layer @S bind {}
  firrtl.module @Top(in %p: !firrtl.uint<2>) {
    %v, %c = firrtl.socket : !firrtl.uint<4>, !firrtl.socket<uint<4>, @S>
    firrtl.layerblock @S {
      // expected-error @below {{'firrtl.drive' op source type '!firrtl.uint<2>' must equal the socket element type '!firrtl.uint<4>'}}
      firrtl.drive %c, %p : !firrtl.uint<2>, !firrtl.socket<uint<4>, @S>
    }
  }
}

// -----

// The sort split is total: ref.define takes references only, never a
// socket capability. Generic operation syntax for the same reason as
// above.
firrtl.circuit "Top" {
  firrtl.layer @S bind {}
  firrtl.module @Top(out %o: !firrtl.probe<uint<1>>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    // expected-error @below {{'firrtl.ref.define' op operand #1 must be reference type}}
    "firrtl.ref.define"(%o, %c) : (!firrtl.probe<uint<1>>, !firrtl.socket<uint<1>, @S>) -> ()
  }
}

// -----

// And dually: socket.delegate takes sockets only, never a reference.
firrtl.circuit "Top" {
  firrtl.layer @S bind {}
  firrtl.module @Top(out %o: !firrtl.socket<uint<1>, @S>) {
    %w = firrtl.wire : !firrtl.probe<uint<1>>
    // expected-error @below {{'firrtl.socket.delegate' op operand #1 must be socket type}}
    "firrtl.socket.delegate"(%o, %w) : (!firrtl.socket<uint<1>, @S>, !firrtl.probe<uint<1>>) -> ()
  }
}

// -----

// No local driver, structurally: the socket's data result has source flow,
// so connect flow verification rejects any local connect to it.
firrtl.circuit "Top" {
  firrtl.layer @S bind {}
  firrtl.module @Top(in %x: !firrtl.uint<1>) {
    %z = firrtl.constant 0 : !firrtl.uint<1>
    firrtl.layerblock @S {
      // expected-note @below {{the destination was defined here}}
      %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
      firrtl.drive %c, %z : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
      // expected-error @below {{connect has invalid flow: the destination expression "v" has source flow, expected sink or duplex flow}}
      firrtl.matchingconnect %v, %x : !firrtl.uint<1>
    }
  }
}

// -----

// Socket ports are output-only: the capability flows up, the driver comes
// down. An input socket port is the banned orientation.
firrtl.circuit "Top" {
  firrtl.layer @S bind {}
  // expected-error @below {{socket ports are output-only; the capability flows up, the driver comes down}}
  firrtl.module @Top(in %cap: !firrtl.socket<uint<1>, @S>) {}
}

// -----

// A socket is a port of its own, never a field of an aggregate.
firrtl.circuit "Top" {
  // expected-error @below {{bundle element "s" cannot have a socket type}}
  firrtl.module @Top(out %io: !firrtl.openbundle<s: socket<uint<1>, @A>>) {}
}

// -----

firrtl.circuit "Top" {
  // expected-error @below {{vector cannot have a socket type}}
  firrtl.module @Top(out %io: !firrtl.openvector<socket<uint<1>, @A>, 2>) {}
}

// -----

// Analog elements contradict the exactly-one-driver contract.
firrtl.circuit "Top" {
  firrtl.layer @S bind {}
  firrtl.module @Top() {
    // expected-error @below {{socket element type cannot be analog; analog is multi-driver, a socket has exactly one driver}}
    %v, %c = firrtl.socket : !firrtl.analog<8>, !firrtl.socket<analog<8>, @S>
  }
}

// -----

// The element law binds the TYPE, not just the declaration: a
// delegation-only module with a socket-of-aggregate port diagnoses at the
// type with no socket op present.
firrtl.circuit "Top" {
  firrtl.layer @S bind {}
  firrtl.module @Top() {}
  // expected-error @below {{socket element type must be a ground type; sockets do not carry aggregates}}
  firrtl.extmodule @Ext(out cap: !firrtl.socket<bundle<a: uint<1>>, @S>)
}

// -----

// ref.sub takes references, never sockets: sockets have no projection.
firrtl.circuit "Top" {
  firrtl.layer @S bind {}
  firrtl.module @Top(in %x: !firrtl.uint<1>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    // expected-error @below {{input must be of reference type}}
    %s = firrtl.ref.sub %c[0] : !firrtl.socket<uint<1>, @S>
    firrtl.layerblock @S {
      firrtl.drive %c, %x : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
  }
}

// -----

// A socket-typed wire is a legal delegation hop (drive-of-wire never
// conflicts with the wire's own arrival define, per checkSingleConnect's
// socket exemption), but two arrivals into the same wire is still an
// ordinary double drive of one dest, caught here as for any other
// FConnectLike destination.
firrtl.circuit "Top" {
  firrtl.layer @S bind {}
  firrtl.module @Leaf(out %cap: !firrtl.socket<uint<1>, @S>) {
    %d, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    firrtl.socket.delegate %cap, %c : !firrtl.socket<uint<1>, @S>
  }
  firrtl.module @Top() {
    %l0_cap = firrtl.instance l0 @Leaf(out cap: !firrtl.socket<uint<1>, @S>)
    %l1_cap = firrtl.instance l1 @Leaf(out cap: !firrtl.socket<uint<1>, @S>)
    %w = firrtl.wire : !firrtl.socket<uint<1>, @S>
    // expected-error @below {{destination cannot be driven by multiple operations}}
    firrtl.socket.delegate %w, %l0_cap : !firrtl.socket<uint<1>, @S>
    // expected-note @below {{other driver is here}}
    firrtl.socket.delegate %w, %l1_cap : !firrtl.socket<uint<1>, @S>
  }
}

// -----

// Sockets are made after width and reset inference.
firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  firrtl.module @Top() {
    firrtl.layerblock @A {
      // expected-error @below {{socket element type must be fully inferred}}
      %v, %c = firrtl.socket : !firrtl.uint, !firrtl.socket<uint, @A>
    }
  }
}

// -----

// Sockets are made after DropConst.
firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  firrtl.module @Top() {
    firrtl.layerblock @A {
      // expected-error @below {{socket element type cannot be const}}
      %v, %c = firrtl.socket : !firrtl.const.uint<1>, !firrtl.socket<const.uint<1>, @A>
    }
  }
}

// -----

// A socket is a colored input lowered, so it always carries a color.
firrtl.circuit "Top" {
  firrtl.module @Top() {
    // expected-error @below {{socket type must carry a layer color}}
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>>
  }
}

// -----

// A socket is a colored input of a module lowered, so an extmodule has none.
firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  // expected-error @below {{only a module may have a socket port}}
  firrtl.extmodule @Ext(out cap: !firrtl.socket<uint<1>, @A>)
  firrtl.module @Top() {}
}

// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-lower-colored-ports))' -split-input-file %s | FileCheck %s

// EXPERIMENTAL.  A colored input becomes an output socket of its color and a
// colored output an output probe of its color.  The child declares the
// socket, and the wire the probe reads, in a layerblock of the color; the
// parent drives the socket and resolves the probe in a layerblock of the
// color.  On both sides a colored proxy wire stands where the old port or
// result stood, so the colored hardware around it is untouched.

// CHECK-LABEL: firrtl.circuit "Top"
firrtl.circuit "Top" {
  firrtl.layer @DV bind {}
  // CHECK:      firrtl.module private @Child(in %x: !firrtl.uint<8>,
  // CHECK-SAME:   out %i: !firrtl.socket<uint<8>, @DV>,
  // CHECK-SAME:   out %o: !firrtl.probe<uint<8>, @DV>)
  firrtl.module private @Child(in %x: !firrtl.uint<8>,
                               in %i: !firrtl.colored<uint<8>, @DV>,
                               out %o: !firrtl.colored<uint<8>, @DV>) {
    // CHECK-NEXT: %[[O:.+]] = firrtl.wire {name = "o"} : !firrtl.colored<uint<8>, @DV>
    // CHECK-NEXT: %[[I:.+]] = firrtl.wire {name = "i"} : !firrtl.colored<uint<8>, @DV>
    // CHECK-NEXT: firrtl.connect %[[O]], %[[I]]
    firrtl.connect %o, %i : !firrtl.colored<uint<8>, @DV>, !firrtl.colored<uint<8>, @DV>
    // CHECK-NEXT: firrtl.layerblock @DV {
    // CHECK-NEXT:   %i_target, %i_target_cap = firrtl.socket : !firrtl.uint<8>, !firrtl.socket<uint<8>, @DV>
    // CHECK-NEXT:   firrtl.socket.delegate %i, %i_target_cap
    // CHECK-NEXT:   firrtl.connect %[[I]], %i_target
    // CHECK-NEXT: }
    // CHECK-NEXT: firrtl.layerblock @DV {
    // CHECK-NEXT:   %o_value = firrtl.wire : !firrtl.uint<8>
    // CHECK-NEXT:   firrtl.connect %o_value, %[[O]]
    // CHECK-NEXT:   %[[S:.+]] = firrtl.ref.send %o_value
    // CHECK-NEXT:   %[[R:.+]] = firrtl.ref.cast %[[S]]
    // CHECK-NEXT:   firrtl.ref.define %o, %[[R]]
    // CHECK-NEXT: }
  }
  // CHECK: firrtl.module @Top
  firrtl.module @Top(in %v: !firrtl.uint<8>, in %w: !firrtl.uint<8>) {
    // CHECK-NEXT: %c_x, %c_i, %c_o = firrtl.instance c @Child(in x: !firrtl.uint<8>, out i: !firrtl.socket<uint<8>, @DV>, out o: !firrtl.probe<uint<8>, @DV>)
    // CHECK-NEXT: %[[CI:.+]] = firrtl.wire {name = "c_i"} : !firrtl.colored<uint<8>, @DV>
    // CHECK-NEXT: firrtl.layerblock @DV {
    // CHECK-NEXT:   firrtl.drive %c_i, %[[CI]]
    // CHECK-NEXT: }
    // CHECK-NEXT: %[[CO:.+]] = firrtl.wire {name = "c_o"} : !firrtl.colored<uint<8>, @DV>
    // CHECK-NEXT: firrtl.layerblock @DV {
    // CHECK-NEXT:   %[[READ:.+]] = firrtl.ref.resolve %c_o
    // CHECK-NEXT:   firrtl.connect %[[CO]], %[[READ]]
    // CHECK-NEXT: }
    %c_x, %c_i, %c_o = firrtl.instance c @Child(in x: !firrtl.uint<8>, in i: !firrtl.colored<uint<8>, @DV>, out o: !firrtl.colored<uint<8>, @DV>)
    firrtl.matchingconnect %c_x, %v : !firrtl.uint<8>
    // CHECK: firrtl.connect %[[CI]], %w
    firrtl.connect %c_i, %w : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    firrtl.layerblock @DV {
      // CHECK: firrtl.node %[[CO]]
      %n = firrtl.node %c_o : !firrtl.colored<uint<8>, @DV>
    }
  }
}

// -----

// What the pass leaves alone: a port with a symbol, and one whose colored leaf is
// not ground.  LowerColors refuses them as before.  A public module's colored
// port is realized like a private one's.
// CHECK-LABEL: firrtl.circuit "LeftAlone"
firrtl.circuit "LeftAlone" {
  firrtl.layer @DV bind {}
  // CHECK: firrtl.module @LeftAlone(out %i: !firrtl.socket<uint<8>, @DV>
  // CHECK-SAME: in %s: !firrtl.colored<uint<8>, @DV> sym @s
  // CHECK-SAME: in %e: !firrtl.enum<a: colored<uint<8>, @DV>>
  firrtl.module @LeftAlone(in %i: !firrtl.colored<uint<8>, @DV>,
                           in %s: !firrtl.colored<uint<8>, @DV> sym @s,
                           in %e: !firrtl.enum<a: colored<uint<8>, @DV>>) {}
}

// -----

// An aggregate port keeps its uncolored leaves, with its own name, and each
// colored leaf becomes a capability of its own, named by its path.  A
// flipped leaf of an input flows out, so it is a probe.
// CHECK-LABEL: firrtl.circuit "Aggregate"
firrtl.circuit "Aggregate" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  // CHECK:      firrtl.module private @Child(
  // CHECK-SAME:   in %i: !firrtl.bundle<x: uint<8>>,
  // CHECK-SAME:   out %i_y: !firrtl.socket<uint<8>, @A>,
  // CHECK-SAME:   out %i_z: !firrtl.probe<uint<8>, @A::@B>,
  // CHECK-SAME:   out %o: !firrtl.vector<bundle<p: uint<1>>, 2>,
  // CHECK-SAME:   out %o_0_q: !firrtl.probe<uint<1>, @A>,
  // CHECK-SAME:   out %o_1_q: !firrtl.probe<uint<1>, @A>,
  // CHECK-SAME:   out %a: !firrtl.socket<uint<1>, @A>,
  // CHECK-SAME:   out %a_b: !firrtl.socket<uint<1>, @A>)
  firrtl.module private @Child(in %i: !firrtl.bundle<x: uint<8>, y: colored<uint<8>, @A>, z flip: colored<uint<8>, @A::@B>>,
                               out %o: !firrtl.vector<bundle<p: uint<1>, q: colored<uint<1>, @A>>, 2>,
                               in %a: !firrtl.bundle<a: colored<uint<1>, @A>, b: colored<uint<1>, @A>>) {
    %z = firrtl.subfield %i[z] : !firrtl.bundle<x: uint<8>, y: colored<uint<8>, @A>, z flip: colored<uint<8>, @A::@B>>
    %y = firrtl.subfield %i[y] : !firrtl.bundle<x: uint<8>, y: colored<uint<8>, @A>, z flip: colored<uint<8>, @A::@B>>
    firrtl.connect %z, %y : !firrtl.colored<uint<8>, @A::@B>, !firrtl.colored<uint<8>, @A>
    %invalid = firrtl.invalidvalue : !firrtl.vector<bundle<p: uint<1>, q: colored<uint<1>, @A>>, 2>
    firrtl.connect %o, %invalid : !firrtl.vector<bundle<p: uint<1>, q: colored<uint<1>, @A>>, 2>, !firrtl.vector<bundle<p: uint<1>, q: colored<uint<1>, @A>>, 2>
    // CHECK:      %[[PI:.+]] = firrtl.wire {name = "i"}
    // CHECK:      %[[X:.+]] = firrtl.subfield %[[PI]][x]
    // CHECK-NEXT: %[[PX:.+]] = firrtl.subfield %i[x]
    // CHECK-NEXT: firrtl.matchingconnect %[[X]], %[[PX]]
    // CHECK:      firrtl.layerblock @A {
    // CHECK-NEXT:   %[[Y:.+]] = firrtl.subfield %[[PI]][y]
    // CHECK-NEXT:   %i_y_target, %i_y_target_cap = firrtl.socket
    // CHECK-NEXT:   firrtl.socket.delegate %i_y, %i_y_target_cap
    // CHECK-NEXT:   firrtl.connect %[[Y]], %i_y_target
  }
  // CHECK: firrtl.module @Aggregate
  firrtl.module @Aggregate(in %v: !firrtl.uint<8>) {
    // CHECK:      %c_i, %c_i_y, %c_i_z, %c_o, %c_o_0_q, %c_o_1_q, %c_a, %c_a_b = firrtl.instance c @Child
    // CHECK-NEXT: %[[CI:.+]] = firrtl.wire {name = "c_i"}
    // CHECK:      %[[CX:.+]] = firrtl.subfield %c_i[x]
    // CHECK-NEXT: %[[PX:.+]] = firrtl.subfield %[[CI]][x]
    // CHECK-NEXT: firrtl.matchingconnect %[[CX]], %[[PX]]
    // CHECK-NEXT: firrtl.layerblock @A {
    // CHECK-NEXT:   %[[PY:.+]] = firrtl.subfield %[[CI]][y]
    // CHECK-NEXT:   firrtl.drive %c_i_y, %[[PY]]
    // CHECK-NEXT: }
    // CHECK-NEXT: firrtl.layerblock @A {
    // CHECK-NEXT:   firrtl.layerblock @A::@B {
    // CHECK-NEXT:     %[[PZ:.+]] = firrtl.subfield %[[CI]][z]
    // CHECK-NEXT:     %[[RZ:.+]] = firrtl.ref.resolve %c_i_z
    // CHECK-NEXT:     firrtl.connect %[[PZ]], %[[RZ]]
    %c_i, %c_o, %c_a = firrtl.instance c @Child(in i: !firrtl.bundle<x: uint<8>, y: colored<uint<8>, @A>, z flip: colored<uint<8>, @A::@B>>,
                                         out o: !firrtl.vector<bundle<p: uint<1>, q: colored<uint<1>, @A>>, 2>,
                                         in a: !firrtl.bundle<a: colored<uint<1>, @A>, b: colored<uint<1>, @A>>)
    %x = firrtl.subfield %c_i[x] : !firrtl.bundle<x: uint<8>, y: colored<uint<8>, @A>, z flip: colored<uint<8>, @A::@B>>
    %y = firrtl.subfield %c_i[y] : !firrtl.bundle<x: uint<8>, y: colored<uint<8>, @A>, z flip: colored<uint<8>, @A::@B>>
    firrtl.connect %x, %v : !firrtl.uint<8>, !firrtl.uint<8>
    firrtl.connect %y, %v : !firrtl.colored<uint<8>, @A>, !firrtl.uint<8>
  }
}

// -----

// A nested color's block sits in its parent's, so the child makes both
// levels, and a parent that already stands in the outer block makes only
// the inner one.
// CHECK-LABEL: firrtl.circuit "Nested"
firrtl.circuit "Nested" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  // CHECK: firrtl.module private @Child
  firrtl.module private @Child(in %i: !firrtl.colored<uint<8>, @A::@B>) {
    // CHECK:      firrtl.layerblock @A {
    // CHECK-NEXT:   firrtl.layerblock @A::@B {
    // CHECK-NEXT:     %i_target, %i_target_cap = firrtl.socket
  }
  // CHECK: firrtl.module @Nested
  firrtl.module @Nested(in %v: !firrtl.uint<8>) {
    firrtl.layerblock @A {
      // CHECK:      firrtl.instance c @Child
      // CHECK-NEXT: %[[CI:.+]] = firrtl.wire
      // CHECK-NEXT: firrtl.layerblock @A::@B {
      // CHECK-NEXT:   firrtl.drive %c_i, %[[CI]]
      %c_i = firrtl.instance c @Child(in i: !firrtl.colored<uint<8>, @A::@B>)
      firrtl.connect %c_i, %v : !firrtl.colored<uint<8>, @A::@B>, !firrtl.uint<8>
    }
  }
}

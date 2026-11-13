// RUN: circt-opt %s -split-input-file | circt-opt -split-input-file | FileCheck %s

// A colored socket declaration and the route of its capability to a port.
// The color rides the capability; the data result never carries it.
// CHECK-LABEL: firrtl.circuit "ColoredDecl"
firrtl.circuit "ColoredDecl" {
  firrtl.layer @Test bind {}
  // CHECK: firrtl.module @Leaf(out %cap: !firrtl.socket<uint<8>, @Test>)
  firrtl.module @Leaf(out %cap: !firrtl.socket<uint<8>, @Test>) {
    // CHECK: %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    // CHECK: firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @Test>
    firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @Test>
  }
  // CHECK: firrtl.module @ColoredDecl
  firrtl.module @ColoredDecl() {
    // CHECK: firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<8>, @Test>)
    %leaf_cap = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<8>, @Test>)
  }
}

// -----

// A nested color round-trips as a nested symbol reference.
// CHECK-LABEL: firrtl.circuit "NestedColor"
firrtl.circuit "NestedColor" {
  firrtl.layer @Test bind {
    firrtl.layer @Deep bind {}
  }
  // CHECK: firrtl.module @NestedColor(out %cap: !firrtl.socket<uint<8>, @Test::@Deep>)
  firrtl.module @NestedColor(out %cap: !firrtl.socket<uint<8>, @Test::@Deep>) {
    // CHECK: %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test::@Deep>
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test::@Deep>
    firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @Test::@Deep>
  }
}

// -----

// Color is part of the type: two sockets of the same element and
// different colors are different types, and a delegate cannot mix them
// (SameTypeOperands).  Two same-colored ones route as one sort.
// CHECK-LABEL: firrtl.circuit "TwoColors"
firrtl.circuit "TwoColors" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {}
  firrtl.module @TwoColors(out %a: !firrtl.socket<uint<1>, @A>,
                           out %b: !firrtl.socket<uint<1>, @B>) {
    // CHECK: firrtl.socket interesting_name : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    %x, %x_cap = firrtl.socket interesting_name : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    // CHECK: firrtl.socket interesting_name : !firrtl.uint<1>, !firrtl.socket<uint<1>, @B>
    %y, %y_cap = firrtl.socket interesting_name : !firrtl.uint<1>, !firrtl.socket<uint<1>, @B>
    firrtl.socket.delegate %a, %x_cap : !firrtl.socket<uint<1>, @A>
    firrtl.socket.delegate %b, %y_cap : !firrtl.socket<uint<1>, @B>
  }
}

// -----

// A drive in a layer block of the socket's color.
// CHECK-LABEL: firrtl.circuit "DriveInColor"
firrtl.circuit "DriveInColor" {
  firrtl.layer @Test bind {}
  firrtl.module @Leaf(out %cap: !firrtl.socket<uint<8>, @Test>) {
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @Test>
  }
  firrtl.module @DriveInColor(in %v: !firrtl.uint<8>) {
    %leaf_cap = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<8>, @Test>)
    // CHECK: firrtl.layerblock @Test
    firrtl.layerblock @Test {
      // CHECK: firrtl.drive %leaf_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
      firrtl.drive %leaf_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    }
  }
}

// -----

// Equality is up to the nesting order: a drive in @A::@B satisfies an
// @A::@B-colored socket, and its enclosing @A block is implied rather
// than extra.
// CHECK-LABEL: firrtl.circuit "NestedDrive"
firrtl.circuit "NestedDrive" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  firrtl.module @NestedDrive(in %v: !firrtl.uint<8>) {
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A::@B>
    firrtl.layerblock @A {
      firrtl.layerblock @A::@B {
        // CHECK: firrtl.drive %cfg_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A::@B>
        firrtl.drive %cfg_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A::@B>
        // CHECK: firrtl.node
        %n = firrtl.node %cfg : !firrtl.uint<8>
      }
    }
  }
}

// -----

// A module colored by `enablelayer` is a matching ambient too: its body
// statements are direct children of the module, so the drive keeps its
// module-level placement while carrying the color.
// CHECK-LABEL: firrtl.circuit "EnableLayerDrive"
firrtl.circuit "EnableLayerDrive" {
  firrtl.layer @Test bind {}
  firrtl.module @Leaf(out %cap: !firrtl.socket<uint<8>, @Test>) {
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @Test>
  }
  // CHECK: firrtl.module @Claimer{{.*}}layers = [@Test]
  firrtl.module @Claimer(in %v: !firrtl.uint<8>) attributes {layers = [@Test]} {
    %leaf_cap = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<8>, @Test>)
    // CHECK: firrtl.drive %leaf_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    firrtl.drive %leaf_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
  }
  firrtl.module @EnableLayerDrive(in %v: !firrtl.uint<8>) {
    firrtl.layerblock @Test {
      %c_v = firrtl.instance c {layers = [@Test]} @Claimer(in v: !firrtl.uint<8>)
      firrtl.matchingconnect %c_v, %v : !firrtl.uint<8>
    }
  }
}

// -----

// Reads of a colored socket's value are legal from the color, and from
// deeper than it, exactly as a colored probe's reads are.
// CHECK-LABEL: firrtl.circuit "ReadInColor"
firrtl.circuit "ReadInColor" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  firrtl.module @ReadInColor(in %v: !firrtl.uint<8>) {
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A>
    firrtl.layerblock @A {
      firrtl.drive %cfg_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A>
      // CHECK: firrtl.node interesting_name %cfg
      %shallow = firrtl.node interesting_name %cfg : !firrtl.uint<8>
      firrtl.layerblock @A::@B {
        // CHECK: firrtl.node interesting_name %cfg
        %deep = firrtl.node interesting_name %cfg : !firrtl.uint<8>
      }
    }
  }
}

// -----

// Both places count, and on one path the deeper one wins: a socket
// colored @A::@B declared in @A is claimed in @A::@B.  A type color that
// repeats the block's layer is allowed and changes nothing.
// CHECK-LABEL: firrtl.circuit "DeclInBlockTypeColor"
firrtl.circuit "DeclInBlockTypeColor" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  firrtl.module @DeclInBlockTypeColor(in %p: !firrtl.uint<1>) {
    firrtl.layerblock @A {
      // CHECK: firrtl.socket interesting_name : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A::@B>
      %deep, %deep_cap = firrtl.socket interesting_name : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A::@B>
      // CHECK: firrtl.socket interesting_name : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      %same, %same_cap = firrtl.socket interesting_name : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      firrtl.drive %same_cap, %p : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      firrtl.layerblock @A::@B {
        firrtl.drive %deep_cap, %p : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A::@B>
      }
    }
  }
}

// -----

// A wire hop inside the block relays a capability minted inside it.
// CHECK-LABEL: firrtl.circuit "HopInBlock"
firrtl.circuit "HopInBlock" {
  firrtl.layer @A bind {}
  firrtl.module @HopInBlock(in %v: !firrtl.uint<8>) {
    firrtl.layerblock @A {
      %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A>
      %w = firrtl.wire : !firrtl.socket<uint<8>, @A>
      // CHECK: firrtl.socket.delegate %w, %cfg_cap
      firrtl.socket.delegate %w, %cfg_cap : !firrtl.socket<uint<8>, @A>
      firrtl.drive %w, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @A>
    }
  }
}

// -----

// Colored data drives a socket whose target exists at least that deep:
// the colored-hardware law for a connect into the target.
// CHECK-LABEL: firrtl.circuit "ColoredDataDrive"
firrtl.circuit "ColoredDataDrive" {
  firrtl.layer @A bind {}
  firrtl.module @ColoredDataDrive(in %p: !firrtl.colored<uint<1>, @A>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    firrtl.layerblock @A {
      // CHECK: firrtl.drive %{{.+}}, %p : !firrtl.colored<uint<1>, @A>, !firrtl.socket<uint<1>, @A>
      firrtl.drive %c, %p : !firrtl.colored<uint<1>, @A>, !firrtl.socket<uint<1>, @A>
      %n = firrtl.node %v : !firrtl.uint<1>
    }
  }
}

// -----

// A color on the element and the layer on the capability say the same
// thing, so they are one type: the element's color folds into the layer.
// The data result is the element, and carries the socket's color.
// CHECK-LABEL: firrtl.circuit "ColoredElement"
firrtl.circuit "ColoredElement" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  // CHECK: firrtl.module @ColoredElement(out %a: !firrtl.socket<uint<1>, @A>, out %b: !firrtl.socket<uint<1>, @A::@B>)
  firrtl.module @ColoredElement(out %a: !firrtl.socket<colored<uint<1>, @A>>,
                                out %b: !firrtl.socket<colored<uint<1>, @A>, @A::@B>) {
    // CHECK: %x, %x_cap = firrtl.socket interesting_name : !firrtl.colored<uint<1>, @A>, !firrtl.socket<uint<1>, @A>
    %x, %x_cap = firrtl.socket interesting_name : !firrtl.colored<uint<1>, @A>, !firrtl.socket<colored<uint<1>, @A>>
    // CHECK: %y, %y_cap = firrtl.socket interesting_name : !firrtl.colored<uint<1>, @A::@B>, !firrtl.socket<uint<1>, @A::@B>
    %y, %y_cap = firrtl.socket interesting_name : !firrtl.colored<uint<1>, @A::@B>, !firrtl.socket<colored<uint<1>, @A::@B>>
    // The two spellings meet at a delegate, which demands equal types.
    firrtl.socket.delegate %a, %x_cap : !firrtl.socket<uint<1>, @A>
    firrtl.socket.delegate %b, %y_cap : !firrtl.socket<colored<uint<1>, @A::@B>>
  }
}


// RUN: circt-opt %s -split-input-file -verify-diagnostics

// An attach is a write in both directions, so a colored operand may not be
// attached to an uncolored one.
firrtl.circuit "Test" {
  firrtl.layer @A bind {}
  firrtl.module @Test(out %base: !firrtl.analog<1>) {
    %x = firrtl.wire : !firrtl.colored<analog<1>, @A>
    // expected-error @below {{'firrtl.attach' op attaches operands that do not exist in the same builds: operand 0 exists in every build, but operand 1 exists only when layer @A is enabled}}
    firrtl.attach %base, %x : !firrtl.analog<1>, !firrtl.colored<analog<1>, @A>
  }
}

// -----

// Nor to one of a deeper color.
firrtl.circuit "Test" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  firrtl.module @Test() {
    %x = firrtl.wire : !firrtl.colored<analog<1>, @A>
    %y = firrtl.wire : !firrtl.colored<analog<1>, @A::@B>
    // expected-error @below {{attaches operands that do not exist in the same builds: operand 0 exists only when layer @A is enabled, but operand 1 exists only when layer @A::@B is enabled}}
    firrtl.attach %x, %y : !firrtl.colored<analog<1>, @A>, !firrtl.colored<analog<1>, @A::@B>
  }
}

// -----

// Nor to one of a sibling color.
firrtl.circuit "Test" {
  firrtl.layer @A bind {}
  firrtl.layer @C bind {}
  firrtl.module @Test() {
    %x = firrtl.wire : !firrtl.colored<analog<1>, @A>
    %y = firrtl.wire : !firrtl.colored<analog<1>, @C>
    // expected-error @below {{attaches operands that do not exist in the same builds: operand 0 exists only when layer @A is enabled, but operand 1 exists only when layer @C is enabled}}
    firrtl.attach %x, %y : !firrtl.colored<analog<1>, @A>, !firrtl.colored<analog<1>, @C>
  }
}

// -----

// Being inside the operand's layer does not make hardware declared outside it
// colored (#7649).
firrtl.circuit "Test" {
  firrtl.layer @A bind {}
  // expected-note @below {{operand is defined here}}
  firrtl.module @Test(out %base: !firrtl.analog<1>) {
    %x = firrtl.wire : !firrtl.colored<analog<1>, @A>
    // expected-note @below {{enclosing layer block is defined here}}
    firrtl.layerblock @A {
      // expected-error @below {{'firrtl.attach' op attaches to "base" which is defined outside its enclosing layer block for layer @A}}
      firrtl.attach %x, %base : !firrtl.colored<analog<1>, @A>, !firrtl.analog<1>
    }
  }
}

// -----

// A field is colored as its declaration says.
firrtl.circuit "Test" {
  firrtl.layer @A bind {}
  firrtl.module @Test(out %base: !firrtl.analog<1>) {
    %x = firrtl.wire : !firrtl.bundle<a: colored<analog<1>, @A>, b: analog<1>>
    %x_a = firrtl.subfield %x[a] : !firrtl.bundle<a: colored<analog<1>, @A>, b: analog<1>>
    // expected-error @below {{operand 0 exists only when layer @A is enabled, but operand 1 exists in every build}}
    firrtl.attach %x_a, %base : !firrtl.colored<analog<1>, @A>, !firrtl.analog<1>
  }
}

// -----

// An attach deeper than its operands joins the net in only some of the builds
// the net exists in.
firrtl.circuit "Test" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  firrtl.module @Test() {
    // expected-note @below {{operand is defined here}}
    %x = firrtl.wire : !firrtl.colored<analog<1>, @A>
    %y = firrtl.wire : !firrtl.colored<analog<1>, @A>
    firrtl.layerblock @A {
      // expected-note @below {{enclosing layer block is defined here}}
      firrtl.layerblock @A::@B {
        // expected-error @below {{'firrtl.attach' op attaches to "x" which is defined outside its enclosing layer block for layer @A::@B}}
        firrtl.attach %x, %y : !firrtl.colored<analog<1>, @A>, !firrtl.colored<analog<1>, @A>
      }
    }
  }
}

// -----

// A colored condition makes an attach that deep, whatever its operands are.
firrtl.circuit "Test" {
  firrtl.layer @A bind {}
  firrtl.extmodule @Drv(out p: !firrtl.analog<1>)
  firrtl.module @Test(in %c: !firrtl.colored<uint<1>, @A>, out %base: !firrtl.analog<1>) {
    %d_p = firrtl.instance d @Drv(out p: !firrtl.analog<1>)
    firrtl.when %c : !firrtl.colored<uint<1>, @A> {
      // expected-error @below {{is deeper than what it attaches: it happens only when layer @A is enabled, but operand 0 exists in every build}}
      firrtl.attach %base, %d_p : !firrtl.analog<1>, !firrtl.analog<1>
    }
  }
}

// -----

// Which element is attached depends on the index.
firrtl.circuit "Test" {
  firrtl.layer @A bind {}
  firrtl.module @Test(in %i: !firrtl.colored<uint<1>, @A>, out %base: !firrtl.analog<1>) {
    %v = firrtl.wire : !firrtl.vector<analog<1>, 2>
    %v_i = firrtl.subaccess %v[%i] : !firrtl.vector<analog<1>, 2>, !firrtl.colored<uint<1>, @A>
    // expected-error @below {{attaches an element selected by an index colored @A, but the vector's elements are uncolored}}
    firrtl.attach %v_i, %base : !firrtl.colored<analog<1>, @A>, !firrtl.analog<1>
  }
}

// -----

// The conditions around an attach need a join.
firrtl.circuit "Test" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {}
  firrtl.module @Test() {
    %a = firrtl.wire : !firrtl.colored<uint<1>, @A>
    %b = firrtl.wire : !firrtl.colored<uint<1>, @B>
    // expected-note @below {{the 'when' is here}}
    firrtl.when %a : !firrtl.colored<uint<1>, @A> {
      // expected-note @below {{the 'when' is here}}
      firrtl.when %b : !firrtl.colored<uint<1>, @B> {
        %x = firrtl.wire : !firrtl.analog<1>
        %y = firrtl.wire : !firrtl.analog<1>
        // expected-error @below {{cannot combine the 'when' condition "b" colored @B with the 'when' condition "a" colored @A: the layer hierarchy is a tree, so these colors have no join}}
        firrtl.attach %x, %y : !firrtl.analog<1>, !firrtl.analog<1>
      }
    }
  }
}

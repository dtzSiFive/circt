// RUN: circt-opt %s | circt-opt | FileCheck %s

// An attach joins its operands into one net, which carries data both ways.
// Its operands must exist in the same builds, and it may be no deeper than
// they are.  These are the attaches that rule accepts.

firrtl.circuit "Attach" {
  firrtl.layer @A bind {
    firrtl.layer @B bind {}
  }
  firrtl.extmodule @Drv(out p: !firrtl.analog<1>)
  firrtl.module @Attach() {}

  // Operands of one color, attached outside their layer.
  // CHECK-LABEL: firrtl.module @SameColor
  firrtl.module @SameColor() {
    %x = firrtl.wire : !firrtl.colored<analog<1>, @A>
    %y = firrtl.wire : !firrtl.colored<analog<1>, @A>
    // CHECK: firrtl.attach %x, %y
    firrtl.attach %x, %y : !firrtl.colored<analog<1>, @A>, !firrtl.colored<analog<1>, @A>
  }

  // The same, inside their layer.
  // CHECK-LABEL: firrtl.module @InOwnLayer
  firrtl.module @InOwnLayer() {
    %x = firrtl.wire : !firrtl.colored<analog<1>, @A>
    %y = firrtl.wire : !firrtl.colored<analog<1>, @A>
    firrtl.layerblock @A {
      // CHECK: firrtl.attach %x, %y
      firrtl.attach %x, %y : !firrtl.colored<analog<1>, @A>, !firrtl.colored<analog<1>, @A>
    }
  }

  // Hardware declared in a layerblock exists where the layer does, whatever
  // its type says, so it exists where hardware colored with that layer does.
  // CHECK-LABEL: firrtl.module @DeclaredInLayer
  firrtl.module @DeclaredInLayer() {
    %x = firrtl.wire : !firrtl.colored<analog<1>, @A::@B>
    firrtl.layerblock @A {
      firrtl.layerblock @A::@B {
        %d_p = firrtl.instance d @Drv(out p: !firrtl.analog<1>)
        // CHECK: firrtl.attach %x, %d_p
        firrtl.attach %x, %d_p : !firrtl.colored<analog<1>, @A::@B>, !firrtl.analog<1>
      }
    }
  }

  // A colored condition no deeper than the operands.
  // CHECK-LABEL: firrtl.module @UnderColoredWhen
  firrtl.module @UnderColoredWhen(in %c: !firrtl.colored<uint<1>, @A>) {
    %x = firrtl.wire : !firrtl.colored<analog<1>, @A>
    %y = firrtl.wire : !firrtl.colored<analog<1>, @A>
    firrtl.when %c : !firrtl.colored<uint<1>, @A> {
      // CHECK: firrtl.attach %x, %y
      firrtl.attach %x, %y : !firrtl.colored<analog<1>, @A>, !firrtl.colored<analog<1>, @A>
    }
  }

  // A field or element is colored as its declaration says.
  // CHECK-LABEL: firrtl.module @Fields
  firrtl.module @Fields() {
    %x = firrtl.wire : !firrtl.bundle<a: colored<analog<1>, @A>, b: analog<1>>
    %v = firrtl.wire : !firrtl.vector<colored<analog<1>, @A>, 2>
    // CHECK: %[[X_A:.+]] = firrtl.subfield %x[a]
    %x_a = firrtl.subfield %x[a] : !firrtl.bundle<a: colored<analog<1>, @A>, b: analog<1>>
    // CHECK: %[[V_1:.+]] = firrtl.subindex %v[1]
    %v_1 = firrtl.subindex %v[1] : !firrtl.vector<colored<analog<1>, @A>, 2>
    // CHECK: firrtl.attach %[[X_A]], %[[V_1]]
    firrtl.attach %x_a, %v_1 : !firrtl.colored<analog<1>, @A>, !firrtl.colored<analog<1>, @A>
  }
}

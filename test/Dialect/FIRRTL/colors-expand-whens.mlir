// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(any(firrtl-expand-whens)))' %s | FileCheck %s

// A layerblock may drive a sink declared outside it when the sink is colored
// at least its layer.  A later connect outside the layerblock is merged with
// that drive, whose value is not in scope there, so the drive leaves the
// layerblock through a wire declared before it.

firrtl.circuit "Top" {
  firrtl.layer @DV bind {}

  // CHECK-LABEL: firrtl.module @ThenWhen
  // CHECK-NEXT:    %s = firrtl.wire : !firrtl.colored<uint<8>, @DV>
  // CHECK-NEXT:    %[[OUT:.+]] = firrtl.wire : !firrtl.colored<uint<8>, @DV>
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %l = firrtl.wire : !firrtl.uint<8>
  // CHECK-NEXT:      firrtl.connect %l, %a
  // CHECK-NEXT:      firrtl.connect %[[OUT]], %l
  // CHECK-NEXT:    }
  // CHECK-NEXT:    %[[MUX:.+]] = firrtl.mux(%c, %b, %[[OUT]])
  // CHECK-NEXT:    firrtl.connect %s, %[[MUX]]
  firrtl.module @ThenWhen(in %a: !firrtl.uint<8>, in %b: !firrtl.uint<8>, in %c: !firrtl.uint<1>) {
    %s = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    firrtl.layerblock @DV {
      %l = firrtl.wire : !firrtl.uint<8>
      firrtl.connect %l, %a : !firrtl.uint<8>, !firrtl.uint<8>
      firrtl.connect %s, %l : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    }
    firrtl.when %c : !firrtl.uint<1> {
      firrtl.connect %s, %b : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    }
  }

  // A `when` inside the layerblock falls back to the driver before it.
  // CHECK-LABEL: firrtl.module @WhenInside
  // CHECK-NEXT:    %s = firrtl.wire : !firrtl.colored<uint<8>, @DV>
  // CHECK-NEXT:    %[[OUT:.+]] = firrtl.wire : !firrtl.colored<uint<8>, @DV>
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK:           %[[IN:.+]] = firrtl.mux(%p, %l, %a)
  // CHECK-NEXT:      firrtl.connect %[[OUT]], %[[IN]]
  // CHECK-NEXT:    }
  // CHECK-NEXT:    %[[MUX:.+]] = firrtl.mux(%c, %b, %[[OUT]])
  // CHECK-NEXT:    firrtl.connect %s, %[[MUX]]
  firrtl.module @WhenInside(in %a: !firrtl.uint<8>, in %b: !firrtl.uint<8>, in %c: !firrtl.uint<1>, in %p: !firrtl.uint<1>) {
    %s = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    firrtl.connect %s, %a : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    firrtl.layerblock @DV {
      %l = firrtl.wire : !firrtl.uint<8>
      firrtl.connect %l, %a : !firrtl.uint<8>, !firrtl.uint<8>
      firrtl.when %p : !firrtl.uint<1> {
        firrtl.connect %s, %l : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
      }
    }
    firrtl.when %c : !firrtl.uint<1> {
      firrtl.connect %s, %b : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    }
  }

  // A second layerblock of the same layer cannot see into the first either.
  // CHECK-LABEL: firrtl.module @TwoBlocks
  // CHECK-NEXT:    %s = firrtl.wire : !firrtl.colored<uint<8>, @DV>
  // CHECK-NEXT:    %[[OUT0:.+]] = firrtl.wire : !firrtl.colored<uint<8>, @DV>
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK:           firrtl.connect %[[OUT0]], %l
  // CHECK-NEXT:    }
  // CHECK-NEXT:    %[[OUT1:.+]] = firrtl.wire : !firrtl.colored<uint<8>, @DV>
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK:           %[[IN:.+]] = firrtl.mux(%p, %m, %[[OUT0]])
  // CHECK-NEXT:      firrtl.connect %[[OUT1]], %[[IN]]
  // CHECK-NEXT:    }
  // CHECK-NEXT:    firrtl.connect %s, %[[OUT1]]
  firrtl.module @TwoBlocks(in %a: !firrtl.uint<8>, in %p: !firrtl.uint<1>) {
    %s = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    firrtl.layerblock @DV {
      %l = firrtl.wire : !firrtl.uint<8>
      firrtl.connect %l, %a : !firrtl.uint<8>, !firrtl.uint<8>
      firrtl.connect %s, %l : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    }
    firrtl.layerblock @DV {
      %m = firrtl.wire : !firrtl.uint<8>
      firrtl.connect %m, %a : !firrtl.uint<8>, !firrtl.uint<8>
      firrtl.when %p : !firrtl.uint<1> {
        firrtl.connect %s, %m : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
      }
    }
  }

  // An invalid value driven from a layerblock is driven from outside it
  // instead, so that a later connect still drops it.
  // CHECK-LABEL: firrtl.module @Invalid
  // CHECK-NEXT:    %s = firrtl.wire : !firrtl.colored<uint<8>, @DV>
  // CHECK-NOT:     firrtl.mux
  // CHECK:         firrtl.connect %s, %a
  firrtl.module @Invalid(in %a: !firrtl.uint<8>, in %c: !firrtl.uint<1>) {
    %s = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    firrtl.layerblock @DV {
      %i = firrtl.invalidvalue : !firrtl.uint<8>
      firrtl.connect %s, %i : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    }
    firrtl.when %c : !firrtl.uint<1> {
      firrtl.connect %s, %a : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    }
  }

  // A layerblock that drives only what it declares is left alone.
  // CHECK-LABEL: firrtl.module @Inside
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %l = firrtl.wire : !firrtl.uint<8>
  // CHECK-NEXT:      firrtl.connect %l, %a
  // CHECK-NEXT:    }
  // CHECK-NEXT:  }
  firrtl.module @Inside(in %a: !firrtl.uint<8>) {
    firrtl.layerblock @DV {
      %l = firrtl.wire : !firrtl.uint<8>
      firrtl.connect %l, %a : !firrtl.uint<8>, !firrtl.uint<8>
    }
  }

  firrtl.module @Top() {}
}

// RUN: circt-opt %s -split-input-file | circt-opt -split-input-file | FileCheck %s

// Local declaration, exported to a port, no drive at this level.
// CHECK-LABEL: firrtl.circuit "LocalDeclExport"
firrtl.circuit "LocalDeclExport" {
  firrtl.layer @S bind {}
  // CHECK: firrtl.module @Leaf(out %freeze_cap: !firrtl.socket<uint<1>, @S>)
  firrtl.module @Leaf(out %freeze_cap: !firrtl.socket<uint<1>, @S>) {
    firrtl.layerblock @S {
      // CHECK: %[[VAL:.+]], %[[CAP:.+]] = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
      %freeze, %cap = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
      // CHECK: firrtl.socket.delegate %freeze_cap, %[[CAP]] : !firrtl.socket<uint<1>, @S>
      firrtl.socket.delegate %freeze_cap, %cap : !firrtl.socket<uint<1>, @S>
      %w = firrtl.wire : !firrtl.uint<1>
      firrtl.matchingconnect %w, %freeze : !firrtl.uint<1>
    }
  }
  firrtl.module @LocalDeclExport() {
    %leaf_freeze_cap = firrtl.instance leaf @Leaf(out freeze_cap: !firrtl.socket<uint<1>, @S>)
  }
}

// -----

// Delegation chain: Leaf declares, Mid delegates, Top drives.
// This is the RFC 5.1 worked example, at the type/ops level (no lowering).
// CHECK-LABEL: firrtl.circuit "DelegationChain"
firrtl.circuit "DelegationChain" {
  firrtl.layer @S bind {}
  firrtl.module @Leaf(out %freeze_cap: !firrtl.socket<uint<1>, @S>) {
    %freeze, %cap = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    firrtl.socket.delegate %freeze_cap, %cap : !firrtl.socket<uint<1>, @S>
  }
  firrtl.module @Mid(out %freeze_cap: !firrtl.socket<uint<1>, @S>) {
    %leaf_freeze_cap = firrtl.instance leaf @Leaf(out freeze_cap: !firrtl.socket<uint<1>, @S>)
    firrtl.socket.delegate %freeze_cap, %leaf_freeze_cap : !firrtl.socket<uint<1>, @S>
  }
  // CHECK: firrtl.module @DelegationChain
  firrtl.module @DelegationChain() {
    %mid_freeze_cap = firrtl.instance mid @Mid(out freeze_cap: !firrtl.socket<uint<1>, @S>)
    %debugMode = firrtl.constant 0 : !firrtl.uint<1>
    // CHECK: firrtl.drive %mid_freeze_cap, %c0_ui1 : !firrtl.uint<1>
    firrtl.layerblock @S {
      firrtl.drive %mid_freeze_cap, %debugMode : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
  }
}

// -----

// A socket driven directly at its own declaration site (legal, degenerate
// per RFC 3.2/Section 4: "a socket decl whose cap was driven locally").
// CHECK-LABEL: firrtl.circuit "DriveAtTop"
firrtl.circuit "DriveAtTop" {
  firrtl.layer @S bind {}
  firrtl.module @DriveAtTop() {
    %val, %cap = firrtl.socket : !firrtl.uint<4>, !firrtl.socket<uint<4>, @S>
    %c0 = firrtl.constant 0 : !firrtl.uint<4>
    // CHECK: firrtl.drive %val_cap, %c0_ui4 : !firrtl.uint<4>
    firrtl.layerblock @S {
      firrtl.drive %cap, %c0 : !firrtl.uint<4>, !firrtl.socket<uint<4>, @S>
      %w = firrtl.wire : !firrtl.uint<4>
      firrtl.matchingconnect %w, %val : !firrtl.uint<4>
    }
  }
}

// -----

// Sockets of every ground type roundtrip.
// CHECK-LABEL: firrtl.circuit "GroundTypes"
firrtl.circuit "GroundTypes" {
  firrtl.layer @S bind {}
  firrtl.module @GroundTypes(in %clk: !firrtl.clock, in %rst: !firrtl.uint<1>,
                             in %areset: !firrtl.asyncreset) {
    %v0, %c0 = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    %v1, %c1 = firrtl.socket : !firrtl.sint<8>, !firrtl.socket<sint<8>, @S>
    %v2, %c2 = firrtl.socket : !firrtl.clock, !firrtl.socket<clock, @S>
    %v3, %c3 = firrtl.socket : !firrtl.asyncreset, !firrtl.socket<asyncreset, @S>

    firrtl.layerblock @S {
      firrtl.drive %c0, %rst : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
    %sz = firrtl.constant 0 : !firrtl.sint<8>
    firrtl.layerblock @S {
      firrtl.drive %c1, %sz : !firrtl.sint<8>, !firrtl.socket<sint<8>, @S>
    }
    firrtl.layerblock @S {
      firrtl.drive %c2, %clk : !firrtl.clock, !firrtl.socket<clock, @S>
    }
    firrtl.layerblock @S {
      firrtl.drive %c3, %areset : !firrtl.asyncreset, !firrtl.socket<asyncreset, @S>
    }
  }
}

// -----

// Declaration surface round-trip: name, name kind, annotations.
// CHECK-LABEL: firrtl.circuit "DeclSurface"
firrtl.circuit "DeclSurface" {
  firrtl.layer @S bind {}
  firrtl.module @DeclSurface(in %a: !firrtl.uint<1>) {
    // CHECK: %frozen, %frozen_cap = firrtl.socket interesting_name {annotations = [{class = "circt.test"}]} : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    %frozen, %frozen_cap = firrtl.socket interesting_name {annotations = [{class = "circt.test"}]} : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    firrtl.layerblock @S {
      firrtl.drive %frozen_cap, %a : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
  }
}

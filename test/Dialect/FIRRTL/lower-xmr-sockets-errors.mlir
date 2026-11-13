// RUN: circt-opt --firrtl-lower-xmr --split-input-file --verify-diagnostics %s

// Reads spread over sibling layer blocks of the socket's color are legal
// IR: the color law asks that each read be enabled by the color, not
// that they share a block.  The target is one wire, though, and it can
// only be declared in one of them, so it would not dominate the others.
// Merging the blocks is a rewrite of somebody else's code, so this
// declines instead of choosing.
firrtl.circuit "SiblingBlocks" {
  firrtl.layer @Test bind {}
  firrtl.module @SiblingBlocks(in %v: !firrtl.uint<8>) {
    // expected-error @below {{is read from more than one layer block of its color; merge the layer blocks first}}
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    firrtl.layerblock @Test {
      firrtl.drive %cfg_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
      %a = firrtl.node interesting_name %cfg : !firrtl.uint<8>
    }
    firrtl.layerblock @Test {
      %b = firrtl.node interesting_name %cfg : !firrtl.uint<8>
    }
  }
}

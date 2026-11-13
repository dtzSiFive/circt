//===- CheckSocketCoverage.cpp - Socket exactly-once coverage check -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass enforces the socket contract's exactly-once coverage law.
//
// The judgment is MODULE-LOCAL by design; that modularity is the design
// claim, not an implementation shortcut.  Within one module, every held
// socket capability (a socket declaration's cap result, or a socket-typed
// instance result) must be consumed exactly once:
//   (a) delegated: the sole src of one socket.delegate to an output socket
//       port (the obligation is discharged here and becomes the
//       parent's), or
//   (b) driven: the dest of exactly one firrtl.drive.
// An output socket port must be delegated-to from inside, or the
// obligation chain has a hole.  Exactly-once then holds globally by induction
// over the instance hierarchy: no global fixpoint, no cross-module analysis.
//
// A public module's exported socket port is the port-ABI trust class:
// whether an integrator drives it is not statically checkable from here,
// and no diagnostic is issued.
//
// A socket-typed wire is a delegation hop, not a new obligation source: it
// must receive exactly one delegate INTO it (the obligation arriving)
// and, once it holds a capability, is subject to the same exactly-once
// consumption law as any other held capability (exported onward or
// driven).
//
// Counting alone cannot see a delegation cycle: wire-to-wire delegates in
// a loop give every member exactly one arrival and consume each exactly
// once, yet no capability was ever minted.
// Well-foundedness is therefore its own clause: every wire's arrival
// chain must terminate at a minting site (a socket declaration's cap
// result or an instance result).
//
// This checker also carries the ban on runtime-conditional routing of a
// capability: a delegate under a when leaves the socket undriven when the
// condition is false; the obligation is unsatisfiable.
//
// The socket declaration's no-local-driver contract needs no code here:
// the data result folds to source flow, so every connect targeting it is
// already rejected by connect flow verification.
//
// Color is not a clause of this law.  It rides the capability inside the
// socket type, so a delegation chain carries it unchanged and the op's
// SameTypeOperands rejects re-coloring; which contexts may discharge an
// obligation is DriveOp's verifier, where the drive-color equality lives.
// What color adds here is a note on an unmet obligation, naming the layer
// block the missing drive belongs in.
//
// Sockets are made only by LowerColoredPorts, so this checks what that pass
// made, and a failure is a compiler bug.  Run it right after.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/FIRRTL/FIRRTLTypes.h"
#include "circt/Dialect/FIRRTL/Passes.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/MapVector.h"

#define DEBUG_TYPE "firrtl-check-socket-coverage"

namespace circt {
namespace firrtl {
#define GEN_PASS_DEF_CHECKSOCKETCOVERAGE
#include "circt/Dialect/FIRRTL/Passes.h.inc"
} // namespace firrtl
} // namespace circt

using namespace circt;
using namespace firrtl;

namespace {
struct CheckSocketCoveragePass
    : public circt::firrtl::impl::CheckSocketCoverageBase<
          CheckSocketCoveragePass> {
  void runOnOperation() override;
};
} // end anonymous namespace

void CheckSocketCoveragePass::runOnOperation() {
  FModuleOp module = getOperation();
  bool anyFailed = false;

  // Capabilities this module holds, each carrying an obligation.
  SmallVector<Value> obligations;
  DenseSet<Value> obligationSet;
  // Consumption sites, keyed by the consumed capability value.
  llvm::MapVector<Value, SmallVector<Operation *, 1>> consumers;
  // Output socket ports defined-to from inside.
  DenseSet<Value> definedPorts;
  // Socket-typed wires, in module order, and the delegates routing a
  // capability into each (a wire's "arrival" side).
  SmallVector<Value> socketWires;
  llvm::MapVector<Value, SmallVector<Operation *, 1>> wireArrivals;

  auto holdObligation = [&](Value cap) {
    obligations.push_back(cap);
    obligationSet.insert(cap);
  };

  // Collect capabilities and consumption sites.  Instances (and hence
  // instance-held obligations) may legally sit under whens or layer
  // blocks; socket decls may not and drives may sit only in layer blocks
  // matching their color, but the op verifiers own those placement laws.
  module.walk([&](Operation *op) {
    if (auto socket = dyn_cast<SocketOp>(op)) {
      ++numSockets;
      holdObligation(socket.getCap());
      return;
    }
    if (isa<InstanceOp, InstanceChoiceOp>(op)) {
      for (auto result : op->getResults())
        if (type_isa<SocketType>(result.getType()))
          holdObligation(result);
      return;
    }
    if (auto wire = dyn_cast<WireOp>(op)) {
      if (type_isa<SocketType>(wire.getResult().getType()))
        socketWires.push_back(wire.getResult());
      return;
    }
    if (auto fwd = dyn_cast<SocketDelegateOp>(op)) {
      consumers[fwd.getSrc()].push_back(fwd);
      // Runtime-conditional routing of a capability is unsatisfiable: an
      // obligation that flows only under a condition leaves the socket
      // undriven when the condition is false.  A layer block is not a
      // run-time condition, and the delegate's own verifier holds it no
      // more gated than the obligation, so only `when` and `match` count.
      Operation *parent = fwd->getParentOp();
      while (isa_and_nonnull<LayerBlockOp>(parent))
        parent = parent->getParentOp();
      if (parent != module) {
        fwd.emitOpError("routes a socket capability conditionally; an "
                        "obligation that flows only under a condition "
                        "leaves the socket undriven otherwise");
        anyFailed = true;
      }
      // Delegate destinations are sink flow: an output port (the export
      // case) or a wire (a delegation hop's arrival). The op verifier
      // already rejects everything else.
      // Only the port case is an export; a wire arrival merely relays the
      // obligation inside this module.
      if (auto arg = dyn_cast<BlockArgument>(fwd.getDest())) {
        ++numExports;
        definedPorts.insert(arg);
      } else if (isa_and_nonnull<WireOp>(fwd.getDest().getDefiningOp())) {
        wireArrivals[fwd.getDest()].push_back(fwd);
      }
      return;
    }
    if (auto drive = dyn_cast<DriveOp>(op)) {
      ++numDrives;
      consumers[drive.getDest()].push_back(drive);
      return;
    }
  });

  // A socket wire is a delegation hop, not a capability source: it must
  // receive exactly one routed-in capability before it can hold one at
  // all. Once it does, the wire is itself a held obligation, subject to
  // the same exactly-once consumption law as a decl or instance result.
  for (Value wire : socketWires) {
    auto arrivals = wireArrivals.lookup(wire);
    if (arrivals.empty()) {
      mlir::emitError(wire.getLoc(), "socket wire has no capability routed "
                                     "into it; wires have no default");
      anyFailed = true;
      continue;
    }
    // Two delegates into the same wire is a double drive of one dest, and
    // the op verifier's checkSingleConnect already rejects that for every
    // SocketDelegateOp -- this pass only ever sees IR where that invariant
    // already holds.
    assert(arrivals.size() == 1 &&
           "checkSingleConnect should reject a second delegate into one wire");
    ++numWireHops;
    holdObligation(wire);
  }

  // Rootedness of arrival chains.
  // The counts in this pass are purely local and balance perfectly on a
  // delegation cycle: every member wire has exactly one arrival and is
  // consumed exactly once, yet no capability was ever minted.
  // Walk each wire's arrival chain toward its origin; a revisit means the
  // "capability" is a phantom circulating among wires.
  enum class Rooting : uint8_t { Unknown, OnPath, Rooted, Cyclic };
  DenseMap<Value, Rooting> rooting;
  for (Value wire : socketWires) {
    if (rooting.lookup(wire) != Rooting::Unknown)
      continue;
    SmallVector<Value> path;
    Value cur = wire;
    Rooting verdict = Rooting::Rooted;
    while (true) {
      Rooting state = rooting.lookup(cur);
      if (state == Rooting::Rooted || state == Rooting::Cyclic) {
        verdict = state;
        break;
      }
      if (state == Rooting::OnPath) {
        // cur closes a cycle over the path's suffix starting at cur.
        // Diagnose the cycle once, here; the exactly-once accounting stays
        // silent on its members by construction, so this is the only
        // diagnostic a pure cycle gets.
        verdict = Rooting::Cyclic;
        auto diag = mlir::emitError(
            cur.getLoc(), "socket wire's capability arrives only from a "
                          "delegation cycle; a capability must originate at "
                          "a socket declaration or an instance");
        for (Value member :
             llvm::drop_begin(path, llvm::find(path, cur) - path.begin()))
          diag.attachNote(wireArrivals.lookup(member).front()->getLoc())
              << "capability circulates through this delegate";
        anyFailed = true;
        break;
      }
      rooting[cur] = Rooting::OnPath;
      path.push_back(cur);
      auto arrivals = wireArrivals.lookup(cur);
      // An arrival-less wire already got its own diagnostic above; the
      // chain ends here and needs no second complaint.
      if (arrivals.empty())
        break;
      Value src = cast<SocketDelegateOp>(arrivals.front()).getSrc();
      // A non-wire source is a minting site: the chain is rooted.
      if (!isa_and_nonnull<WireOp>(src.getDefiningOp()))
        break;
      cur = src;
    }
    for (Value v : path)
      rooting[v] = verdict;
  }

  // Exactly-once accounting per held capability.
  for (Value obligation : obligations) {
    // Reject users that are neither exports nor drives before counting, so
    // affinity errors always point at real consumption sites.
    for (Operation *user : obligation.getUsers()) {
      if (auto fwd = dyn_cast<SocketDelegateOp>(user)) {
        if (fwd.getSrc() == obligation)
          continue;
        // A wire obligation's own arrival delegate targets it as dest:
        // that is the wire's definition, already accounted for above, not
        // a consumption of it.
        if (fwd.getDest() == obligation)
          continue;
      }
      if (auto drive = dyn_cast<DriveOp>(user))
        if (drive.getDest() == obligation)
          continue;
      user->emitOpError("socket capability may only be delegated through "
                        "socket.delegate or claimed by firrtl.drive");
      anyFailed = true;
    }

    auto sites = consumers.lookup(obligation);
    if (sites.empty()) {
      auto diag = mlir::emitError(
          obligation.getLoc(),
          "socket is neither driven nor exported; sockets have no default");
      if (auto result = dyn_cast<OpResult>(obligation))
        if (auto inst = dyn_cast<FInstanceLike>(result.getOwner()))
          diag.attachNote(result.getOwner()->getLoc())
              << "socket capability enters through port \""
              << cast<StringAttr>(
                     inst.getPortNamesAttr()[result.getResultNumber()])
                     .getValue()
              << "\" of instance \"" << inst.getInstanceName() << "\"";
      // Name the color: the obligation is dischargeable only from a
      // matching layer block, and pointing there is the whole difference
      // between "undriven" and "undrivable".
      if (auto layer = type_cast<SocketType>(obligation.getType()).getLayer())
        diag.attachNote() << "the socket is colored " << layer
                          << "; its drive belongs in a matching layer block";
      anyFailed = true;
      continue;
    }
    if (sites.size() > 1) {
      auto diag = sites[1]->emitOpError(
          "socket capability is affine; second consumption here");
      diag.attachNote(sites[0]->getLoc()) << "first consumption here";
      anyFailed = true;
    }
  }

  // Any consumption keyed by a value this module does not hold is a claim
  // on a capability that was never held here (e.g. driving one of our own
  // output socket ports, whose obligation belongs to the parent, or a
  // socket wire that failed its own arrival check above and so was never
  // added as an obligation).
  for (auto &[value, sites] : consumers) {
    if (obligationSet.contains(value))
      continue;
    for (Operation *site : sites) {
      site->emitOpError("consumes a socket capability this module does not "
                        "hold; capabilities are held only as a socket "
                        "declaration's cap result or a socket-typed "
                        "instance result");
      anyFailed = true;
    }
  }

  // Output socket ports must be defined-to from inside.
  for (BlockArgument arg : module.getBodyBlock()->getArguments()) {
    if (!type_isa<SocketType>(arg.getType()))
      continue;
    if (module.getPortDirection(arg.getArgNumber()) != Direction::Out)
      continue;
    if (definedPorts.contains(arg))
      continue;
    mlir::emitError(arg.getLoc(),
                    "socket output port is never defined; the obligation "
                    "chain has a hole");
    anyFailed = true;
  }

  if (anyFailed)
    signalPassFailure();
}

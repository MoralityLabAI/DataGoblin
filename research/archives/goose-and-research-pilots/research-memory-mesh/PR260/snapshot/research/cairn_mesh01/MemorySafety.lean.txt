/-!
CAIRN-MESH-07: Formal safety properties for federated research memory and simulated settlement.

Formalizes:
1. Complete ancestry with bounded unknown-as-denied (`activeFuel`)
2. Author-owned tombstones (`isAuthorRevoked`, wrong-author revocation preservation)
3. Monotone suppression under growing revocation sets (`activeFuel_antitone_revocations`)
4. Idempotent simulated settlement preserving budget cap and refusing revoked claims (`settle`)
5. Partitioned peer staleness until revocation delivery (no claim of instantaneous global deletion)
6. Decidable finite fixture trace checked by `decide` for differential Python replay.

Refinement assumptions (abstract model -> Python runtime `Store` / `BudgetLedger` / `DurableSettlementLedger`):
- Collision-free SHA-256 content addressing maps canonical claim bodies injectively to `ClaimId`.
- Authenticated signatures bind each claim/revocation to its `AuthorId` before entering `Store`.
- SQLite transactions serialize single-node reads/writes; retries fail closed on contention.
- Bounded depth (`fuel ≤ 32`) and ancestry size (`MAX_ANCESTRY = 128`) treat overflows as denied (`false`).
- Network partitions delay message delivery; revocation convergence holds only upon delivery to a replica.
-/

abbrev ClaimId := Nat
abbrev AuthorId := Nat
abbrev JobId := Nat

-- Original abstract predicate retained for backward compatibility.
def Eligible (revoked : ClaimId → Prop) (ancestry : List ClaimId) : Prop :=
  ∀ a, a ∈ ancestry → ¬ revoked a

theorem denied_of_revoked_ancestor (revoked : ClaimId → Prop)
    (ancestry : List ClaimId) (a : ClaimId)
    (member : a ∈ ancestry) (denied : revoked a) :
    ¬ Eligible revoked ancestry := by
  intro allowed
  exact allowed a member denied

theorem eligible_antitone (old new : ClaimId → Prop)
    (ancestry : List ClaimId)
    (hExtend : ∀ a, old a → new a)
    (allowed : Eligible new ancestry) : Eligible old ancestry := by
  intro a member denied
  exact allowed a member (hExtend a denied)

-- Concrete finite state model for runtime refinement.
structure ClaimRecord where
  id : ClaimId
  author : AuthorId
  deps : List ClaimId
  deriving DecidableEq, Repr

structure Revocation where
  target : ClaimId
  author : AuthorId
  deriving DecidableEq, Repr

structure MeshState where
  claims : List ClaimRecord
  revocations : List Revocation
  deriving DecidableEq, Repr

def findClaim (claims : List ClaimRecord) (cid : ClaimId) : Option ClaimRecord :=
  claims.find? (fun c => c.id == cid)

def isAuthorRevoked (revs : List Revocation) (cid : ClaimId) (author : AuthorId) : Bool :=
  revs.any (fun r => r.target == cid && r.author == author)

/-- Complete ancestry check with explicit depth bound `fuel`.
    Unknown claims, missing dependencies, author-revoked ancestors, and depth exhaustion all fail closed (`false`). -/
def activeFuel (st : MeshState) : Nat → ClaimId → Bool
  | 0, _ => false
  | fuel + 1, cid =>
      match findClaim st.claims cid with
      | none => false
      | some rec =>
          if isAuthorRevoked st.revocations cid rec.author then
            false
          else
            rec.deps.all (fun d => activeFuel st fuel d)

theorem depth_zero_denied (st : MeshState) (cid : ClaimId) :
    activeFuel st 0 cid = false := rfl

theorem unknown_claim_denied (st : MeshState) (fuel : Nat) (cid : ClaimId)
    (hMissing : findClaim st.claims cid = none) :
    activeFuel st (fuel + 1) cid = false := by
  simp [activeFuel, hMissing]

theorem author_revoked_denied (st : MeshState) (fuel : Nat) (cid : ClaimId) (rec : ClaimRecord)
    (hFind : findClaim st.claims cid = some rec)
    (hRev : isAuthorRevoked st.revocations cid rec.author = true) :
    activeFuel st (fuel + 1) cid = false := by
  simp [activeFuel, hFind, hRev]

theorem missing_dep_denied (st : MeshState) (fuel : Nat) (cid d : ClaimId) (rec : ClaimRecord)
    (hFind : findClaim st.claims cid = some rec)
    (hMem : d ∈ rec.deps)
    (hDepFalse : activeFuel st fuel d = false) :
    activeFuel st (fuel + 1) cid = false := by
  simp only [activeFuel, hFind]
  cases hRev : isAuthorRevoked st.revocations cid rec.author
  · simp only [Bool.false_eq_true, ↓reduceIte, List.all_eq_false]
    exact ⟨d, hMem, by simp [hDepFalse]⟩
  · simp

/-- Extending the revocation list is monotone for suppression: an active claim under `newRevs`
    must also have been active under `oldRevs` (equivalently, once denied it stays denied). -/
theorem activeFuel_antitone_revocations
    (claims : List ClaimRecord) (oldRevs newRevs : List Revocation)
    (hSub : ∀ r, r ∈ oldRevs → r ∈ newRevs) :
    ∀ fuel cid,
      activeFuel ⟨claims, newRevs⟩ fuel cid = true →
      activeFuel ⟨claims, oldRevs⟩ fuel cid = true := by
  intro fuel
  induction fuel with
  | zero =>
      intro cid h
      simp [activeFuel] at h
  | succ f ih =>
      intro cid h
      simp only [activeFuel] at h ⊢
      cases hFind : findClaim claims cid with
      | none =>
          rw [hFind] at h
          contradiction
      | some rec =>
          simp only [hFind] at h ⊢
          have hNotOld : isAuthorRevoked oldRevs cid rec.author = false := by
            cases hOld : isAuthorRevoked oldRevs cid rec.author with
            | false => rfl
            | true =>
                simp only [isAuthorRevoked, List.any_eq_true] at hOld
                rcases hOld with ⟨r, hrMem, hrEq⟩
                have hNewTrue : isAuthorRevoked newRevs cid rec.author = true := by
                  simp only [isAuthorRevoked, List.any_eq_true]
                  exact ⟨r, hSub r hrMem, hrEq⟩
                simp [hNewTrue] at h
          rw [hNotOld]
          simp only [Bool.false_eq_true, ↓reduceIte, List.all_eq_true]
          cases hNew : isAuthorRevoked newRevs cid rec.author with
          | true =>
              rw [hNew] at h
              simp at h
          | false =>
              rw [hNew] at h
              simp only [Bool.false_eq_true, ↓reduceIte, List.all_eq_true] at h
              intro d hd
              exact ih d (h d hd)

/-- Adding a revocation authored by someone other than any claim's author preserves `isAuthorRevoked`
    for every claim with a distinct author. -/
theorem wrong_author_revocation_no_effect (revs : List Revocation) (r : Revocation)
    (cid : ClaimId) (author : AuthorId) (hDiff : r.author ≠ author) :
    isAuthorRevoked (r :: revs) cid author = isAuthorRevoked revs cid author := by
  have hFalse : (r.target == cid && r.author == author) = false := by
    cases hEq : (r.author == author)
    · simp
    · exfalso
      exact hDiff (beq_iff_eq.mp hEq)
  simp [isAuthorRevoked, hFalse]

-- Idempotent simulated settlement model.
structure SettlementLedger where
  cap : Nat
  spent : Nat
  settled : List JobId
  deriving DecidableEq, Repr

def settle (st : MeshState) (fuel : Nat) (ledger : SettlementLedger)
    (job : JobId) (cid : ClaimId) (cost : Nat) : Option SettlementLedger :=
  if job ∈ ledger.settled then
    none
  else if activeFuel st fuel cid = false then
    none
  else if ledger.spent + cost ≤ ledger.cap then
    some { ledger with spent := ledger.spent + cost, settled := job :: ledger.settled }
  else
    none

theorem settle_preserves_cap (st : MeshState) (fuel : Nat)
    (ledger ledger' : SettlementLedger) (job : JobId) (cid : ClaimId) (cost : Nat)
    (hSettle : settle st fuel ledger job cid cost = some ledger') :
    ledger'.spent ≤ ledger'.cap := by
  unfold settle at hSettle
  split at hSettle
  · contradiction
  · split at hSettle
    · contradiction
    · split at hSettle
      · rename_i hBound
        cases hSettle
        exact hBound
      · contradiction

theorem settle_refuses_duplicate (st : MeshState) (fuel : Nat)
    (ledger ledger' : SettlementLedger) (job : JobId) (cid cid2 : ClaimId) (cost cost2 : Nat)
    (hFirst : settle st fuel ledger job cid cost = some ledger') :
    settle st fuel ledger' job cid2 cost2 = none := by
  unfold settle at hFirst
  split at hFirst
  · contradiction
  · split at hFirst
    · contradiction
    · split at hFirst
      · cases hFirst
        simp [settle]
      · contradiction

theorem settle_refuses_inactive_claim (st : MeshState) (fuel : Nat)
    (ledger : SettlementLedger) (job : JobId) (cid : ClaimId) (cost : Nat)
    (hInactive : activeFuel st fuel cid = false) :
    settle st fuel ledger job cid cost = none := by
  simp [settle, hInactive]

-- Partition model: delivering a revocation to peer A does not instantaneously delete on partitioned peer B.
def fixtureRoot : ClaimRecord := ⟨1, 10, []⟩
def fixtureChild : ClaimRecord := ⟨2, 20, [1]⟩
def fixtureDeep : ClaimRecord := ⟨3, 20, [2]⟩
def fixtureRevRoot : Revocation := ⟨1, 10⟩
def fixtureWrongRev : Revocation := ⟨1, 20⟩

theorem partitioned_peer_may_be_stale :
    let peerB : MeshState := ⟨[fixtureRoot, fixtureChild], []⟩
    let peerA : MeshState := ⟨[fixtureRoot, fixtureChild], [fixtureRevRoot]⟩
    let peerBSynced : MeshState := ⟨[fixtureRoot, fixtureChild], [fixtureRevRoot]⟩
    activeFuel peerA 4 2 = false ∧
    activeFuel peerB 4 2 = true ∧
    activeFuel peerBSynced 4 2 = false := by
  decide

/-- Concrete finite differential fixture trace (12 boolean checkpoints) verified by `decide`.
    Replayed identically against Python `Store` + `BudgetLedger` + `DurableSettlementLedger`. -/
def differentialTrace : List Bool :=
  let s0 : MeshState := ⟨[fixtureChild], []⟩                                         -- child before root
  let s1 : MeshState := ⟨[fixtureRoot, fixtureChild], []⟩                            -- root arrives
  let s2 : MeshState := ⟨[fixtureRoot, fixtureChild], [fixtureWrongRev]⟩             -- wrong-author revoke
  let s3 : MeshState := ⟨[fixtureRoot, fixtureChild, fixtureDeep], [fixtureWrongRev]⟩ -- 3-node chain
  let s4 : MeshState := ⟨[fixtureRoot, fixtureChild, fixtureDeep], [fixtureWrongRev, fixtureRevRoot]⟩ -- author revoke
  let l0 : SettlementLedger := ⟨10, 0, []⟩
  let l1 := (settle s2 4 l0 101 2 6).getD l0
  [
    activeFuel s0 4 2,                            -- 0: false (missing root)
    activeFuel s1 4 2,                            -- 1: true  (complete ancestry)
    activeFuel s2 4 2,                            -- 2: true  (wrong-author revoke ignored)
    activeFuel s3 2 3,                            -- 3: false (depth bound 2 < 3 nodes)
    activeFuel s3 3 3,                            -- 4: true  (depth bound 3 suffices)
    (settle s2 4 l0 101 2 6).isSome,              -- 5: true  (first settlement succeeds)
    (settle s2 4 l1 101 2 1).isSome,              -- 6: false (duplicate job refused)
    (settle s2 4 l1 102 2 5).isSome,              -- 7: false (cap exceeded: 6+5 > 10)
    (settle s2 4 l1 103 2 4).isSome,              -- 8: true  (exact remaining cap 6+4 <= 10)
    activeFuel s4 4 2,                            -- 9: false (transitive author revocation)
    activeFuel s4 4 3,                            -- 10: false (2-hop transitive revocation)
    (settle s4 4 l1 104 2 1).isSome               -- 11: false (revoked claim settlement refused)
  ]

def expectedDifferentialTrace : List Bool :=
  [false, true, true, false, true, true, false, false, true, false, false, false]

theorem differential_fixture_verified :
    differentialTrace = expectedDifferentialTrace := by
  decide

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

/-!
## CAIRN-MESH-09 Hardened Authority & Settlement Invariants

Extends the settlement model with:
- Grant expiry enforcement at settlement (`now ≤ grant.expiresAt`)
- Cumulative per-grant budget conservation (`grantUsed + cost ≤ grant.maxBudget`)
- Strict actor binding (caller actor ∈ grant.allowedActors ∧ claim.author == actor)
- Interleaved revocation race safety (revoking before commit guarantees refusal)
-/

abbrev GrantId := Nat

structure HardenedGrant where
  grantId : GrantId
  maxBudget : Nat
  expiresAt : Nat
  allowedActors : List AuthorId
  deriving DecidableEq, Repr

structure HardenedLedger where
  cap : Nat
  spent : Nat
  grantSpent : GrantId → Nat
  settled : List JobId

def claimAuthor (st : MeshState) (cid : ClaimId) : Option AuthorId :=
  (findClaim st.claims cid).map (fun c => c.author)

def updateGrantSpent (f : GrantId → Nat) (gid : GrantId) (delta : Nat) : GrantId → Nat :=
  fun g => if g == gid then f g + delta else f g

def settleHardened (st : MeshState) (fuel : Nat) (ledger : HardenedLedger)
    (grant : HardenedGrant) (job : JobId) (actor : AuthorId) (cid : ClaimId)
    (cost : Nat) (now : Nat) : Option HardenedLedger :=
  if job ∈ ledger.settled then
    none
  else if now > grant.expiresAt then
    none
  else if actor ∉ grant.allowedActors then
    none
  else if claimAuthor st cid != some actor then
    none
  else if activeFuel st fuel cid = false then
    none
  else if ledger.spent + cost ≤ ledger.cap ∧ ledger.grantSpent grant.grantId + cost ≤ grant.maxBudget then
    some {
      cap := ledger.cap
      spent := ledger.spent + cost
      grantSpent := updateGrantSpent ledger.grantSpent grant.grantId cost
      settled := job :: ledger.settled
    }
  else
    none

theorem settleHardened_refuses_expired (st : MeshState) (fuel : Nat) (ledger : HardenedLedger)
    (grant : HardenedGrant) (job : JobId) (actor : AuthorId) (cid : ClaimId)
    (cost now : Nat) (hExp : now > grant.expiresAt) :
    settleHardened st fuel ledger grant job actor cid cost now = none := by
  simp [settleHardened, hExp]

theorem settleHardened_refuses_wrong_actor (st : MeshState) (fuel : Nat) (ledger : HardenedLedger)
    (grant : HardenedGrant) (job : JobId) (actor : AuthorId) (cid : ClaimId)
    (cost now : Nat) (hActor : actor ∉ grant.allowedActors) :
    settleHardened st fuel ledger grant job actor cid cost now = none := by
  simp [settleHardened, hActor]

theorem settleHardened_refuses_claim_author_mismatch (st : MeshState) (fuel : Nat)
    (ledger : HardenedLedger) (grant : HardenedGrant) (job : JobId) (actor : AuthorId)
    (cid : ClaimId) (cost now : Nat) (hMismatch : claimAuthor st cid ≠ some actor) :
    settleHardened st fuel ledger grant job actor cid cost now = none := by
  have hBne : (claimAuthor st cid != some actor) = true := by
    simp [bne_iff_ne, hMismatch]
  simp [settleHardened, hBne]

theorem settleHardened_preserves_caps (st : MeshState) (fuel : Nat)
    (ledger ledger' : HardenedLedger) (grant : HardenedGrant) (job : JobId)
    (actor : AuthorId) (cid : ClaimId) (cost now : Nat)
    (hOk : settleHardened st fuel ledger grant job actor cid cost now = some ledger') :
    ledger'.spent ≤ ledger'.cap ∧ ledger'.grantSpent grant.grantId ≤ grant.maxBudget := by
  unfold settleHardened at hOk
  split at hOk
  · contradiction
  · split at hOk
    · contradiction
    · split at hOk
      · contradiction
      · split at hOk
        · contradiction
        · split at hOk
          · contradiction
          · split at hOk
            · rename_i hBounds
              cases hOk
              simp [updateGrantSpent, hBounds.1, hBounds.2]
            · contradiction

theorem settleHardened_refuses_duplicate_job (st : MeshState) (fuel : Nat)
    (ledger ledger' : HardenedLedger) (grant grant2 : HardenedGrant) (job : JobId)
    (actor actor2 : AuthorId) (cid cid2 : ClaimId) (cost cost2 now now2 : Nat)
    (hFirst : settleHardened st fuel ledger grant job actor cid cost now = some ledger') :
    settleHardened st fuel ledger' grant2 job actor2 cid2 cost2 now2 = none := by
  unfold settleHardened at hFirst
  split at hFirst
  · contradiction
  · split at hFirst
    · contradiction
    · split at hFirst
      · contradiction
      · split at hFirst
        · contradiction
        · split at hFirst
          · contradiction
          · split at hFirst
            · cases hFirst
              simp [settleHardened]
            · contradiction

theorem settleHardened_refuses_after_revocation_race (st : MeshState) (fuel : Nat)
    (ledger : HardenedLedger) (grant : HardenedGrant) (job : JobId) (actor : AuthorId)
    (cid : ClaimId) (rec : ClaimRecord) (cost now : Nat)
    (hFind : findClaim st.claims cid = some rec) :
    let stRevoked : MeshState := ⟨st.claims, ⟨cid, rec.author⟩ :: st.revocations⟩
    settleHardened stRevoked (fuel + 1) ledger grant job actor cid cost now = none := by
  intro stRevoked
  have hRev : isAuthorRevoked stRevoked.revocations cid rec.author = true := by
    simp [stRevoked, isAuthorRevoked]
  have hInactive : activeFuel stRevoked (fuel + 1) cid = false :=
    author_revoked_denied stRevoked fuel cid rec hFind hRev
  simp [settleHardened, hInactive]

def hardenedDifferentialTrace : List Bool :=
  let sValid : MeshState := ⟨[fixtureRoot, fixtureChild], []⟩
  let sRevoked : MeshState := ⟨[fixtureRoot, fixtureChild], [fixtureRevRoot]⟩
  let g : HardenedGrant := ⟨1, 25, 2000, [10, 20]⟩
  let l0 : HardenedLedger := ⟨100, 0, fun _ => 0, []⟩
  let l1 := (settleHardened sValid 4 l0 g 201 20 2 20 1900).getD l0
  [
    (settleHardened sValid 4 l0 g 200 20 2 20 2001).isSome,   -- 0: false (expired at commit)
    (settleHardened sValid 4 l0 g 201 10 2 20 1900).isSome,   -- 1: false (claim authored by 20, actor 10)
    (settleHardened sValid 4 l0 g 201 99 2 20 1900).isSome,   -- 2: false (actor 99 not in allowedActors)
    (settleHardened sValid 4 l0 g 201 20 2 20 1900).isSome,   -- 3: true  (valid first settlement, 20/25)
    (settleHardened sValid 4 l1 g 202 20 2 10 1901).isSome,   -- 4: false (cumulative grant overspend 20+10>25)
    (settleHardened sValid 4 l1 g 203 20 2 5 1902).isSome,    -- 5: true  (within cumulative grant cap 20+5<=25)
    (settleHardened sRevoked 4 l1 g 204 20 2 5 1903).isSome   -- 6: false (revocation race denies commit)
  ]

theorem hardened_differential_verified :
    hardenedDifferentialTrace = [false, false, false, true, false, true, false] := by
  decide

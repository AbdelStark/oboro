import ProductGrammar
import GroupedPoint

/-! Decode the challenges for rows, live positions and group starts.
A prefix records only values obtained before the pending field address. -/

namespace MixGrammar
open OracleAddress TranscriptHistory HashDependencies CheckpointCovers
open M31Tower IndexedClaims ProductGrammar
open ExpansionMasks (octets scheme)
noncomputable section

set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {t : Address → Digest} {db past : History} {k : ℕ} {prev : Digest}
variable {g : Grammar t} {tile : Fin 336}

abbrev Segment (t : Address → Digest) := Address → History → Option (Probe (scheme codec t))

def Placed (g : Grammar t) (i : Fin 336) (db past : History) (read : Segment t) : Prop :=
  ∀ (more : History) (x : Address) p, more ⊆ db → (∃ y, (x,y) ∈ db) →
    read x more = some p →
    Runs (scheme codec t) (slice (scheme codec t) db x) (g i x (past ++ more)) p

variable {I J : Type} [Fintype I] [DecidableEq I] [Fintype J]

structure Plan (I J : Type) where
  label : I → List Bool
  valid : ∀ i, Valid (label i)
  row : I → Bool
  bits : J → I → Bool
  values : J → E16

variable {plan : Plan I J} {x : I → E16} {done todo : List I} {i : I}

def probe (t : Address → Digest) (p : Plan I J) (x : I → E16) (done : List I) (i : I) :=
  mixing (scheme codec t) FieldDraw.encode (fixed _ ()) p.row p.bits (fun _ => p.values)
    x done i

def live (p : Plan I J) := Live (mix p.row p.bits p.values)

/-- The update of the current variable leaves all the other fixed
coordinates alone. No values from a future answer are used. -/
theorem step {z : E16}
    (prior : Replay (parser g) db (live plan x done))
    (seen : Draw (parser g) db (probe t plan x done i) FieldDraw.encode z) :
    Replay (parser g) db (live plan (Function.update x i z) (done ++ [i])) := by
  obtain ⟨y, rec, limb⟩ := seen
  refine Replay.step (prior.implies (fun h _ _ => h)) rec ?_
  intro _ guard
  by_contra stuck
  refine guard ⟨z,limb,(),rfl,?_⟩
  intro v eq
  by_contra nz
  apply stuck
  refine ⟨_, ?_, nz⟩
  intro j hj
  by_cases ji : j = i
  · simp [ji]
  · simp [ji, eq j (by simpa [ji] using hj)]

inductive Outcome (P I : Type)
  | ask (p : P)
  | finish (x : I → E16) (prev : Digest) (k : ℕ) (rest : History)

open Classical in
def scan (t : Address → Digest) (p : Plan I J) (addr : Address) :
    List I → List I → (I → E16) → Digest → ℕ → History → Option (Outcome (Probe (scheme codec t)) I)
  | [], _, x, prev, k, more => some (.finish x prev k more)
  | i::todo, done, x, prev, k, more =>
    if more = [] then
      if fieldKey .sumcheck (p.label i) prev k addr then some (.ask (probe t p x done i))
      else none
    else do
      let (z,w,j,rest) ← FieldDraw.consume OracleAddress.wire .sumcheck (p.label i) prev k [] more
      scan t p addr todo (done ++ [i]) (Function.update x i z) w j rest

abbrev Next (t : Address → Digest) (I : Type) := (I → E16) → Digest → ℕ → Segment t

def dispatch (next : Next t I) (addr : Address) : Outcome (Probe (scheme codec t)) I → Option (Probe (scheme codec t))
  | .ask p => some p
  | .finish x prev k rest => next x prev k addr rest

def segment (p : Plan I J) (next : Next t I) (todo done : List I) (x : I → E16)
    (prev : Digest) (k : ℕ) : Segment t :=
  fun addr more => (scan t p addr todo done x prev k more).bind (dispatch next addr)

variable {next : Next t I} {used : History} {z : E16} {last : Digest} {j : ℕ}

theorem seen (chain : Chain t db k prev past)
    (inst : Placed g tile db past (segment plan next (i::todo) done x prev k))
    (r : Round .sumcheck (plan.label i) prev k used z last j)
    (sub : used ⊆ db) :
    Draw (parser g) db (probe t plan x done i) FieldDraw.encode z := by
  apply r.record (i := tile) chain (plan.valid i) sub _ (fun _ _ _ _ f => f)
  intro addr y key mem
  rw [← List.append_nil past]
  apply inst _ addr _ (List.nil_subset _) ⟨y,mem⟩
  simp only [segment,scan,↓reduceIte,key,Option.bind_some,dispatch]

theorem continueAt
    (inst : Placed g tile db past (segment plan next (i::todo) done x prev k))
    (r : Round .sumcheck (plan.label i) prev k used z last j)
    (sub : used ⊆ db) :
    Placed g tile db (past ++ used)
      (segment plan next todo (done ++ [i]) (Function.update x i z) last j) := by
  intro more addr p extra mem hit
  rw [List.append_assoc]
  apply inst _ addr _ (List.append_subset.mpr ⟨sub,extra⟩) mem
  have ne : used ++ more ≠ [] := by simp [r.nonempty]
  simp only [segment,scan,ne,↓reduceIte,r.read more]
  exact hit

/-- The outgoing statement says exactly how much of the available
history was used, even if the caller supplied a longer transcript. -/
def Justified (g : Grammar t) (tile : Fin 336) (db past more : History)
    (plan : Plan I J) (next : Next t I) (order : List I) :
    Outcome (Probe (scheme codec t)) I → Prop
  | .ask p => Replay (parser g) db (p.pre db)
  | .finish x c k rest => ∃ consumed, more = consumed ++ rest ∧
      Chain t db k c (past ++ consumed) ∧ Placed g tile db (past ++ consumed) (next x c k) ∧
      Replay (parser g) db (live plan x order)

theorem replay {addr : Address} {more : History} {out : Outcome (Probe (scheme codec t)) I}
    (chain : Chain t db k prev past)
    (inst : Placed g tile db past (segment plan next todo done x prev k))
    (ok : Replay (parser g) db (live plan x done))
    (sub : more ⊆ db) (hit : scan t plan addr todo done x prev k more = some out) :
    Justified g tile db past more plan next (done ++ todo) out := by
  induction todo generalizing done past more x prev k with
  | nil =>
    simp only [scan,Option.some.injEq] at hit
    subst out
    rw [List.append_nil,Justified]
    refine ⟨[], rfl, ?_⟩
    rw [List.append_nil]
    refine ⟨chain, ?_, ok⟩
    intro more addr p sub mem final
    apply inst _ addr _ sub mem
    exact final
  | cons i todo ih =>
    rw [scan] at hit
    split at hit
    · split at hit
      · cases hit
        exact ok.implies fun h _ _ => h
      · contradiction
    · obtain ⟨⟨z,c,j,tail⟩,read,hit'⟩ := Option.bind_eq_some_iff.mp hit
      obtain ⟨used,rfl,hf,hs,hm⟩ := (FieldDraw.specification _).mp read
      have r : Round .sumcheck (plan.label i) prev k used z c j := ⟨hf,hs,hm⟩
      obtain ⟨known,extra⟩ := List.append_subset.mp sub
      have result := ih (extend_fields chain (plan.valid i) hf known)
        (continueAt inst r known) (step ok (seen chain inst r known)) extra hit'
      rw [List.append_assoc,List.singleton_append] at result
      cases out with
      | ask => exact result
      | finish v h m rest =>
        obtain ⟨l,rfl,history,placed,pr⟩ := result
        exact ⟨used ++ l, (List.append_assoc ..).symm,
          by rwa [List.append_assoc] at history, by rwa [List.append_assoc] at placed, pr⟩

theorem start {addr : Address} {more : History} {out : Outcome (Probe (scheme codec t)) I}
    (chain : Chain t db k prev past)
    (inst : Placed g tile db past (segment plan next todo [] 0 prev k))
    (inj : Function.Injective plan.bits) (wrong : ∃ j, plan.values j ≠ 0)
    (sub : more ⊆ db) (hit : scan t plan addr todo [] 0 prev k more = some out) :
    Justified g tile db past more plan next todo out := by
  obtain ⟨j,h⟩ := wrong
  obtain ⟨v,nz⟩ := separates plan.row inj h
  exact replay chain inst (.start ⟨v,by simp,nz⟩) sub hit

omit [DecidableEq I] in
theorem finish {more tail : History} (all : ∀ i, i ∈ done)
    (ok : Justified g tile db past more plan next done (.finish x prev k tail)) :
    ∃ used, more = used ++ tail ∧ Chain t db k prev (past ++ used) ∧
      Placed g tile db (past ++ used) (next x prev k) ∧
      Replay (parser g) db (mix plan.row plan.bits plan.values x ≠ 0) := by
  obtain ⟨used,eq,history,inst,claim⟩ := ok
  refine ⟨used,eq,history,inst,claim.implies ?_⟩
  rintro ⟨v,agree,nz⟩
  rwa [show v = x from funext fun i => agree i (all i)] at nz

open GroupedPoint (Cells Challenges bits)

variable {rows positions : ℕ}

def labels (lo : ℕ) : Challenges rows (Fin positions) → List Bool
  | .inl r => if r.val < lo then octets ("low-output-coordinate".toList.map Char.toNat)
              else octets ("high-output-coordinate".toList.map Char.toNat)
  | .inr (.inl _) => octets ("position".toList.map Char.toNat)
  | .inr (.inr _) => octets ("group-start".toList.map Char.toNat)

theorem labels_ok (lo : ℕ) (i : Challenges rows (Fin positions)) : Valid (labels lo i) := by
  rcases i with r|p|g
  · rw [labels]
    split <;> unfold Valid <;> decide +kernel
  · rw [labels]; unfold Valid; decide +kernel
  · rw [labels]; unfold Valid; decide +kernel

/-- 'positions' excludes global position zero. It has no challenge.
The fourteen group draws similarly exclude the start at zero. -/
def order (rows positions : ℕ) : List (Challenges rows (Fin positions)) :=
  (List.finRange rows).map Sum.inl ++
  (List.finRange positions).map (fun p => Sum.inr (Sum.inl p)) ++
  (List.finRange 14).map (fun g => Sum.inr (Sum.inr g))

theorem all (i : Challenges rows (Fin positions)) : i ∈ order rows positions := by
  rcases i with r|p|g <;> simp [order]

theorem unique : (order rows positions).Nodup := by
  simp only [order,List.nodup_append]
  refine ⟨⟨List.Nodup.map (by intro a b eq; simpa using eq) (List.nodup_finRange _),
    List.Nodup.map (by intro a b eq; simpa using eq) (List.nodup_finRange _), ?_⟩,
    List.Nodup.map (by intro a b eq; simpa using eq) (List.nodup_finRange _), ?_⟩
  · simp
  · intro j mem h hh
    obtain ⟨v, _, rfl⟩ := List.mem_map.mp hh
    rintro rfl
    simp at mem

theorem length : (order rows positions).length = rows + positions + 14 := by
  simp [order,Nat.add_assoc]

def indexed (lo : ℕ) (d : Cells rows (Fin positions) → E16) :
    Plan (Challenges rows (Fin positions)) (Cells rows (Fin positions)) :=
  ⟨labels lo,labels_ok lo,Sum.isLeft,bits,d⟩

/-- All rounds start with a zero-filled assignment. The initial false
cell can be any nonzero discrepancy in the padded table. -/
theorem indexed_prefix {addr : Address} {more : History} {lo : ℕ}
    {d : Cells rows (Fin positions) → E16}
    {next : Next t (Challenges rows (Fin positions))}
    {out : Outcome (Probe (scheme codec t)) (Challenges rows (Fin positions))}
    (chain : Chain t db k prev past)
    (inst : Placed g tile db past
      (segment (indexed lo d) next (order rows positions) [] 0 prev k))
    (wrong : ∃ j, d j ≠ 0) (sub : more ⊆ db)
    (hit : scan t (indexed lo d) addr (order rows positions) [] 0 prev k more = some out) :
    Justified g tile db past more (indexed lo d) next (order rows positions) out :=
  start chain inst GroupedPoint.injective wrong sub hit

/-- Bind a complete assignment to actual minimal streams in schedule order. -/
inductive Sent (p : Plan I J) (v : I → E16) :
    List I → History → Digest → ℕ → Digest → ℕ → Prop where
  | nil {c k} : Sent p v [] [] c k c k
  | cons {c k i l used rest u j w m} :
      Round .sumcheck (p.label i) c k used (v i) u j →
      Sent p v l rest u j w m →
      Sent p v (i::l) (used ++ rest) c k w m

theorem received {v : I → E16}
    (sent : Sent plan v todo used prev k last j) (addr : Address) (tail : History)
    (agree : ∀ i, i ∉ todo → x i = v i) :
    scan t plan addr todo done x prev k (used ++ tail) = some (.finish v last j tail) := by
  induction sent generalizing done x with
  | nil =>
    rw [show x = v from funext fun i => agree i (by simp)]
    rfl
  | @cons c k i l used rest u j w m r _ ih =>
    have ne : used ++ (rest ++ tail) ≠ [] := by simp [r.nonempty]
    rw [List.append_assoc,scan,ite_eq_right ne]
    simp only [r.read (rest ++ tail)]
    apply ih
    intro a ha
    by_cases h : a = i
    · simp [h]
    · rw [Function.update_of_ne h, agree a (by simp [h,ha])]

theorem complete {lo : ℕ} {d : Cells rows (Fin positions) → E16}
    {next : Next t (Challenges rows (Fin positions))}
    {v : Challenges rows (Fin positions) → E16} {tail : History}
    (chain : Chain t db k prev past)
    (inst : Placed g tile db past
      (segment (indexed lo d) next (order rows positions) [] 0 prev k))
    (wrong : ∃ j, d j ≠ 0) (sub : used ++ tail ⊆ db)
    (sent : Sent (indexed lo d) v (order rows positions) used prev k last j) :
    Chain t db j last (past ++ used) ∧ Placed g tile db (past ++ used) (next v last j) ∧
    Replay (parser g) db (mix Sum.isLeft bits d v ≠ 0) := by
  have ok := indexed_prefix chain inst wrong sub
    (received sent initial tail (fun i h => (h (all i)).elim))
  obtain ⟨consumed,eq,result⟩ := finish all ok
  cases List.append_cancel_right eq
  exact result

end
end MixGrammar

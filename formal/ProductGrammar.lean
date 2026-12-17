import OracleAddress
import ProductReplay

/-! The two indexed-round messages and the indexed-coordinate field stream.
The history can stop before any coordinate, including on incomplete databases. -/

namespace ProductGrammar
open OracleAddress TranscriptHistory HashDependencies CheckpointCovers
open ProductReplay CircleSpace M31Tower IndexedSteps
open ExpansionMasks (octets scheme)
noncomputable section

set_option maxHeartbeats 800000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

abbrev History := TranscriptHistory.Log Address
variable {t : Address → Digest} {db past : History} {k : ℕ} {prev : Digest}

def label := octets ("indexed-coordinate".toList.map Char.toNat)
def message (c : Digest) (n : ℕ) (u : E16) : Event :=
  ⟨c,n+1,octets ("data".toList.map Char.toNat),
    octets ("indexed-round".toList.map Char.toNat),List.ofFn (FieldDraw.wire u)⟩

theorem label_ok : Valid label := by unfold Valid; decide +kernel

theorem message_ok (c : Digest) (n : ℕ) (u : E16) (room : n+1 < 2^64) :
    (message c n u).valid := by
  refine ⟨room, ?_, ?_, ?_⟩
  · change Valid (octets ("data".toList.map Char.toNat))
    unfold Valid
    decide +kernel
  · change Valid (octets ("indexed-round".toList.map Char.toNat))
    unfold Valid
    decide +kernel
  · change Valid (List.ofFn (FieldDraw.wire u))
    simp only [Valid, List.length_ofFn]
    decide

def number (x : Address) := FieldDraw.fromWire (ReachableColumns.get x.val 113)

theorem number_value (c : Digest) (n : ℕ) (u : E16) (x : Address)
    (eq : x.val = (message c n u).wire) : number x = some u := by
  let e := message c n u
  let start := List.ofFn c ++ u64 (n+1) ++ u64 (e.tag.length / 8) ++ e.tag ++
      u64 (e.label.length / 8) ++ e.label ++ u64 (e.data.length / 8)
  have size : start.length = 8 * 113 := by
    simp only [start, List.length_append, List.length_ofFn, u64]
    change 512 + 64 + 64 + (octets ("data".toList.map Char.toNat)).length + 64 +
      (octets ("indexed-round".toList.map Char.toNat)).length + 64 = 8*113
    decide +kernel
  have rep : x.val = start ++ List.ofFn (FieldDraw.wire u) := by
    rw [eq]
    simp only [start, e, Event.wire, message, sized, List.append_assoc, List.append_nil]
  have ok : ReachableColumns.get x.val 113 = FieldDraw.wire u := by
    funext j
    rw [ReachableColumns.get, rep, ← size, List.drop_left]
    rw [List.getElem?_ofFn, dite_eq_left j.isLt]
    rfl
  rw [number, ok, FieldDraw.wire_decode]

def matchWord (c : Digest) (n : ℕ) (x : Address) : Option E16 :=
  (number x).bind fun u =>
    if n+1 < 2^64 ∧ x.val = (message c n u).wire then some u else none

theorem exact_word (x : Address) (u : E16) :
    matchWord prev k x = some u ↔ k+1 < 2^64 ∧ x.val = (message prev k u).wire := by
  constructor
  · intro hm
    rw [matchWord,Option.bind_eq_some_iff] at hm
    obtain ⟨v, _, h⟩ := hm
    split at h
    · cases h; assumption
    · contradiction
  · rintro ⟨room, hw⟩
    rw [matchWord,number_value prev k u x hw,Option.bind_some]
    exact ite_eq_left ⟨room,hw⟩

theorem extend_word {x : Address} {v : Digest} {u : E16}
    (chain : Chain t db k prev past)
    (ok : matchWord prev k x = some u) (seen : (x,v) ∈ db) :
    Chain t db (k+1) v (past ++ [(x,v)]) := by
  obtain ⟨step,eq⟩ := (exact_word x u).mp ok
  have valid := message_ok prev k u step
  have bind : x = frame _ valid := Subtype.ext eq
  subst x
  exact .step chain _ valid rfl rfl (by dsimp only [message]; decide +kernel) (by dsimp only [message]; decide +kernel) _ seen

variable {phase : FieldDraw.Phase} {name : List Bool}

theorem extend_fields {last : Digest} {j : ℕ} {l : History}
    (chain : Chain t db k prev past)
    (validName : Valid name)
    (frames : FieldDraw.Frames OracleAddress.wire phase name prev k l last j)
    (known : l ⊆ db) : Chain t db j last (past ++ l) := by
  induction frames generalizing past with
  | nil => simpa only [List.append_nil] using chain
  | @cons i x h y l out j step eq _ ih =>
    have valid := FieldDraw.valid phase validName h step
    have bind : x = frame _ valid := Subtype.ext eq
    subst x
    have chain' := Chain.step chain _ valid rfl rfl (by dsimp only [FieldDraw.event]; decide +kernel)
      (by dsimp only [FieldDraw.event]; decide +kernel) y (known List.mem_cons_self)
    have tail := ih chain' (List.Subset.trans (List.subset_cons_of_subset _ (List.Subset.refl _)) known)
    simpa only [List.append_assoc,List.singleton_append] using tail

variable {n : ℕ}

def charge (t : Address → Digest) (a b : Coeff E16 (n+1)) (total p q : E16) :=
  productRound (scheme codec t) FieldDraw.encode M31Tower.two
    (part a 0) (part a 1) (part b 0) (part b 1) p (total-p) q

theorem before (t : Address → Digest) (a b : Coeff E16 (n+1)) (total p q : E16)
    (db : History) : (charge t a b total p q).pre db ↔ total ≠ dot a b := by
  change p + (total-p) ≠ _ ↔ _
  rw [ends, add_sub_cancel]

def fieldKey (phase : FieldDraw.Phase) (name : List Bool) (c : Digest) (n : ℕ) (x : Address) : Prop :=
  n+1 < 2^64 ∧ x.val = (FieldDraw.event phase name c n).wire

open Classical in
/-- Look ahead only to the address of the next field draw. Reject partial
pairs, retries as fresh coordinates, wrong counters and noncanonical words. -/
def scan (t : Address → Digest) (x : Address) :
    (n : ℕ) → Coeff E16 n → Coeff E16 n → E16 → Digest → ℕ → History →
    Option (Probe (scheme codec t))
  | 0, _, _, _, _, _, _ => none
  | _+1, a, b, total, c, k, (u,h)::(v,g)::rest => do
    let p ← matchWord c k u
    let q ← matchWord h (k+1) v
    if rest = [] then
      if fieldKey .sumcheck label g (k+2) x then some (charge t a b total p q) else none
    else
      let (z,w,j,tail) ← FieldDraw.consume OracleAddress.wire .sumcheck label g (k+2) [] rest
      scan t x _ (ProductReplay.next z a) (ProductReplay.next z b)
        (ProductReplay.eval total p q z) w j tail
  | _+1, _, _, _, _, _, _ => none

/-- Agreement only on addresses assigned to this tile and segment.
A grammar may decode the earlier statements through reachable digests. -/
def Installed (g : Grammar t) (i : Fin 336) (db past : History)
    (a b : Coeff E16 n) (total : E16) (c : Digest) (k : ℕ) : Prop :=
  ∀ (more : History) (x : Address) p, more ⊆ db → (∃ y, (x,y) ∈ db) →
    scan t x n a b total c k more = some p →
    Runs (scheme codec t) (slice (scheme codec t) db x) (g i x (past ++ more)) p

variable {g : Grammar t} {i : Fin 336} {a b : Coeff E16 (n+1)} {total p q : E16}
    {u v x : Address} {h w : Digest}


/-- Consume exactly the shortest stream of blocks giving sixteen limbs. -/
structure Round (phase : FieldDraw.Phase) (name : List Bool)
    (c : Digest) (k : ℕ) (used : History) (z : E16) (last : Digest) (j : ℕ) :
    Prop where
  frames : FieldDraw.Frames OracleAddress.wire phase name c k used last j
  sample : FieldDraw.sample (used.map Prod.snd) = some z
  minimal : ∀ l t r, used = l ++ t :: r → (FieldDraw.gathered l).length < 16

variable {used : History} {z : E16} {last : Digest} {j : ℕ}

theorem Round.read (r : Round phase name w k used z last j) (more : History) :
    FieldDraw.consume OracleAddress.wire phase name w k [] (used ++ more) =
      some (z,last,j,more) :=
  (FieldDraw.specification _).mpr ⟨used,rfl,r.frames,r.sample,r.minimal⟩

theorem Round.nonempty (r : Round phase name w k used z last j) : used ≠ [] := by
  rintro rfl
  have hh := r.read []
  simp [FieldDraw.consume] at hh


/-- Record the first block at the exact next address. The suffix is used
only to compute the field element, never to choose the probe. -/
theorem Round.record {probe : Probe (scheme codec t)}
    (r : Round phase name prev k used z last j)
    (chain : Chain t db k prev past) (validName : Valid name)
    (known : used ⊆ db)
    (read : ∀ x y, fieldKey phase name prev k x → (x,y) ∈ db →
      Runs (scheme codec t) (slice (scheme codec t) db x) (g i x past) probe)
    (localTest : ∀ x y, fieldKey phase name prev k x → (x,y) ∈ db →
      probe.test db y → probe.test (slice (scheme codec t) db x) y) :
    Draw (parser g) db probe FieldDraw.encode z := by
  obtain ⟨⟨x,y⟩,l,rfl⟩ := List.exists_cons_of_ne_nil r.nonempty
  have key : fieldKey phase name prev k x := by
    cases r.frames with
    | cons room eq _ => exact ⟨room,eq⟩
  have seen : Recorded (parser g) db probe y := by
    have ok := FieldDraw.valid phase validName prev key.1
    have eq : x = frame _ ok := Subtype.ext key.2
    subst x
    have mem := known List.mem_cons_self
    exact OracleAddress.recorded chain _ ok rfl mem (read _ _ key mem) (localTest _ _ key mem)
  have parsed := r.read []
  rw [List.append_nil] at parsed
  exact FieldDraw.parsed seen parsed

theorem Round.draw (r : Round .sumcheck label w (k+2) used z last j)
    (chain : Chain t db k prev past)
    (inst : Installed g i db past a b total prev k)
    (first : matchWord prev k u = some p)
    (second : matchWord h (k+1) v = some q)
    (members : [(u,h),(v,w)] ⊆ db) (known : used ⊆ db) :
    Draw (parser g) db (charge t a b total p q) FieldDraw.encode z := by
  have one := extend_word chain first (v := h) (members (by simp))
  have both := extend_word one second (v := w) (members (by simp))
  rw [List.append_assoc,List.singleton_append] at both
  apply r.record (i := i) both label_ok known _ (fun _ _ _ _ f => f)
  intro x y key seen
  exact inst [(u,h),(v,w)] x _ members ⟨y,seen⟩
    (by simp only [scan, first, second, ↓reduceIte, key]; rfl)

theorem Installed.step (inst : Installed g i db past a b total prev k)
    (first : matchWord prev k u = some p)
    (second : matchWord h (k+1) v = some q)
    (members : [(u,h),(v,w)] ⊆ db) (known : used ⊆ db)
    (r : Round .sumcheck label w (k+2) used z last j) :
    Installed g i db (past ++ [(u,h),(v,w)] ++ used)
      (ProductReplay.next z a) (ProductReplay.next z b)
      (ProductReplay.eval total p q z) last j := by
  intro more x probe sub seen hit
  rw [List.append_assoc, List.append_assoc]
  apply inst _ x _ (List.append_subset.mpr ⟨members,List.append_subset.mpr ⟨known,sub⟩⟩) seen
  have ne : used ++ more ≠ [] := by simp [r.nonempty]
  simp only [List.cons_append,List.nil_append,scan,first,second,ne,↓reduceIte,r.read more]
  exact hit

theorem chain_step (chain : Chain t db k prev past)
    (first : matchWord prev k u = some p) (second : matchWord h (k+1) v = some q)
    (members : [(u,h),(v,w)] ⊆ db) (known : used ⊆ db)
    (r : Round .sumcheck label w (k+2) used z last j) :
    Chain t db j last (past ++ [(u,h),(v,w)] ++ used) := by
  apply extend_fields _ label_ok r.frames known
  have two := extend_word (extend_word chain first (v := h) (members (by simp))) second
    (v := w) (members (by simp))
  rwa [List.append_assoc,List.singleton_append] at two

theorem advance {K X : Type} [Field K] {s : Layout X FieldPrefix.Digest}
    {parse : Parser s} {db : DB X} {encode : K → List ℕ}
    (two : (2 : K) ≠ 0) {n : ℕ} (a b : Coeff K (n+1)) (total p q z : K)
    (wrong : Replay parse db (total ≠ dot a b))
    (draw : Draw parse db (productRound s encode two
      (part a 0) (part a 1) (part b 0) (part b 1) p (total-p) q) encode z) :
    Replay parse db (ProductReplay.eval total p q z ≠
      dot (ProductReplay.next z a) (ProductReplay.next z b)) := by
  rw [ProductReplay.wire]
  exact productStep two (part a 0) (part a 1) (part b 0) (part b 1)
    p (total-p) q (wrong.implies fun h e => h (by rw [ends, ← e, add_sub_cancel])) draw

/-- Even a prefix with no valid continuation needs a proof of the
precondition. Only fully recorded previous rounds can propagate one. -/
theorem prefix_replay {n : ℕ} {a b : Coeff E16 n} {more : History}
    {probe : Probe (scheme codec t)}
    (chain : Chain t db k prev past)
    (inst : Installed g i db past a b total prev k)
    (wrong : Replay (parser g) db (total ≠ dot a b))
    (sub : more ⊆ db)
    (hit : scan t x n a b total prev k more = some probe) :
    Replay (parser g) db (probe.pre db) := by
  induction n generalizing prev past k more total with
  | zero => simp [scan] at hit
  | succ n ih =>
    match more with
    | [] | [_] => simp [scan] at hit
    | (u,h)::(v,w)::rest =>
      rw [scan] at hit
      obtain ⟨p,first,hp⟩ := Option.bind_eq_some_iff.mp hit
      obtain ⟨q,second,hq⟩ := Option.bind_eq_some_iff.mp hp
      have members : [(u,h),(v,w)] ⊆ db := by
        simp only [List.cons_subset] at sub
        simp [sub.1,sub.2.1]
      split at hq
      · split at hq
        · cases hq
          exact wrong.implies (before t a b total p q db).mpr
        · contradiction
      · obtain ⟨⟨z,last,j,tail⟩,read,hit'⟩ := Option.bind_eq_some_iff.mp hq
        obtain ⟨used,rfl,hf,hs,hm⟩ := (FieldDraw.specification _).mp read
        have r : Round .sumcheck label w (k+2) used z last j := ⟨hf,hs,hm⟩
        simp only [List.cons_subset,List.append_subset] at sub
        have known := sub.2.2.1
        apply ih (chain_step chain first second members known r)
          (inst.step first second members known r) _ sub.2.2.2 hit'
        exact advance M31Tower.two a b total p q z wrong
          (r.draw chain inst first second members known)

/-- A complete run described by its wire events alone. No draw or
precondition is assumed in the witness. -/
inductive Sent : History → Digest → ℕ → List E16 → E16 → E16 → Digest → ℕ → Prop where
  | done {c k total} : Sent [] c k [] total total c k
  | step {c k u h v w p q z zs total finalValue used tail last j out m} :
      matchWord c k u = some p →
      matchWord h (k+1) v = some q →
      Round .sumcheck label w (k+2) used z last j →
      Sent tail last j zs (ProductReplay.eval total p q z) finalValue out m →
      Sent ((u,h)::(v,w)::(used ++ tail)) c k (z::zs) total finalValue out m

theorem checks {log : History} {zs : List E16} {finalValue : E16} {out : Digest} {m : ℕ}
    {a b : Coeff E16 zs.length}
    (ok : Sent log prev k zs total finalValue out m)
    (chain : Chain t db k prev past)
    (inst : Installed g i db past a b total prev k) (sub : log ⊆ db) :
    Checks (parser g) db FieldDraw.encode M31Tower.two zs a b total finalValue ∧
    Chain t db m out (past ++ log) := by
  induction ok generalizing past with
  | done => exact ⟨.done,by simpa only [List.append_nil] using chain⟩
  | @step c k u h v w p q z zs total finalValue used tail last j out m first second r _ ih =>
    simp only [List.cons_subset,List.append_subset] at sub
    have mem : [(u,h),(v,w)] ⊆ db := by simp [sub.1,sub.2.1]
    have known := sub.2.2.1
    have draw := r.draw chain inst first second mem known
    obtain ⟨rest,full⟩ := ih (chain_step chain first second mem known r)
      (inst.step first second mem known r) sub.2.2.2
    refine ⟨Checks.step (p := p) (t := q) draw rest,?_⟩
    simpa only [List.append_assoc,List.cons_append,List.nil_append] using full

open Classical in
/-- Dispatch to a previously installed grammar on every other segment. -/
def attach (g : Grammar t) (i : Fin 336) (past : History)
    {n : ℕ} (a b : Coeff E16 n) (total : E16) (prev : Digest) (k : ℕ) : Grammar t :=
  fun l x history =>
    if l = i ∧ history.take past.length = past then
      match scan t x n a b total prev k (history.drop past.length) with
      | some p => .done p
      | none => g l x history
    else g l x history

theorem placed {n : ℕ} (a b : Coeff E16 n) :
    Installed (attach g i past a b total prev k) i db past a b total prev k := by
  intro more x probe _ _ hit
  simp only [attach,List.take_left,List.drop_left,hit,↓reduceIte,and_self]
  exact .done _

theorem attached {n : ℕ} {a b : Coeff E16 n}
    {l : Fin 336} {log : History} {probe : Probe (scheme codec t)}
    (path : Prefix (scheme codec t) OracleAddress.first (slice (scheme codec t) db x) x log)
    (read : Runs (scheme codec t) (slice (scheme codec t) db x)
      (attach g i past a b total prev k l x log) probe)
    (enter : past ⊆ db → Chain t db k prev past ∧
        Replay (parser (attach g i past a b total prev k)) db (total ≠ dot a b)) :
    Runs (scheme codec t) (slice (scheme codec t) db x) (g l x log) probe ∨
    Replay (parser (attach g i past a b total prev k)) db (probe.pre db) := by
  unfold attach at read
  split at read
  · next eq =>
      split at read
      · next value hit =>
          cases read
          have sub : log ⊆ db :=
            List.Subset.trans (visible path) (List.Subset.trans (slice_sub _ _ _) (slice_sub _ _ _))
          have h : past ++ log.drop past.length = log := by
            exact (congrArg (· ++ log.drop past.length) eq.2.symm).trans (List.take_append_drop _ _)
          have parts := List.append_subset.mp (show past ++ log.drop past.length ⊆ db by rwa [h])
          obtain ⟨chain,wrong⟩ := enter parts.1
          exact .inr (prefix_replay chain (placed (g := g) (i := i) a b) wrong parts.2 hit)
      · exact .inl read
  · exact .inl read

end
end ProductGrammar

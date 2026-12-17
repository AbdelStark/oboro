import PcsMix

/-! Binding of the three row evaluations before each recursive challenge. -/
namespace PcsRows
open OracleAddress TranscriptHistory HashDependencies CheckpointCovers
open M31Tower (E16)
open ProductGrammar (Round History fieldKey extend_fields)
open ExpansionMasks (octets scheme)
open JointInputs (u32)
open ColumnCells (cells)
open CircleSpace (Coeff)
open CircleSteps (Domain)
open IndexedSteps (poly)
open CircleGenerator (firstFold foldAt)
open RowBindings (Index paired next Wrong probe Checks)
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {t : Address → Digest} {db past : History} {k i : ℕ} {prev : Digest}
    {g : Grammar t} {tile : Fin 336}

abbrev Words := Fin 3 → E16

def event (c : Digest) (k i : ℕ) (v : Words) : Event :=
  ⟨c,k+1,octets ("pcs-interlevel-round".toList.map Char.toNat),
    u32 i,cells (List.ofFn v)⟩

theorem label_ok (i : ℕ) : Valid (u32 i) := by
  simp [Valid,u32]

theorem valid (room : k+1 < 2^64) (v : Words) : (event prev k i v).valid := by
  refine ⟨room, ?_, label_ok i, ?_⟩
  · change Valid (octets ("pcs-interlevel-round".toList.map Char.toNat))
    unfold Valid
    decide +kernel
  · simp only [event,Valid,ColumnCells.size,List.length_ofFn]
    decide

theorem recover (v : Words) (x : Address)
    (eq : x.val = (event prev k i v).wire) :
    ColumnCells.parse 3 (x.val.drop (8*120)) = some v := by
  let e := event prev k i v
  let head := List.ofFn prev ++ u64 (k+1) ++ u64 (e.tag.length / 8) ++ e.tag ++
      u64 (e.label.length / 8) ++ e.label ++ u64 (e.data.length / 8)
  have size : head.length = 8 * 120 := by
    simp only [head, List.length_append, List.length_ofFn, u64]
    change 512 + 64 + 64 + (octets ("pcs-interlevel-round".toList.map Char.toNat)).length +
      64 + (u32 i).length + 64 = 8*120
    rw [u32,List.length_ofFn]
    decide +kernel
  have rep : x.val = head ++ cells (List.ofFn v) := by
    rw [eq]
    simp only [head,e,Event.wire,event,sized,List.append_assoc,List.append_nil]
  rw [rep,← size,List.drop_left]
  exact (ColumnCells.packed _ _).mpr rfl

def read (c : Digest) (k i : ℕ) (x : Address) : Option Words :=
  (ColumnCells.parse 3 (x.val.drop (8*120))).bind fun v =>
    if k+1 < 2^64 ∧ x.val = (event c k i v).wire then some v else none

theorem exact (v : Words) (x : Address) :
    read prev k i x = some v ↔ k+1 < 2^64 ∧ x.val = (event prev k i v).wire := by
  constructor
  · intro hm
    rw [read,Option.bind_eq_some_iff] at hm
    obtain ⟨u,_,h⟩ := hm
    split at h
    · cases h; assumption
    · contradiction
  · rintro ⟨room,hw⟩
    rw [read,recover v x hw,Option.bind_some]
    exact ite_eq_left ⟨room,hw⟩

theorem extend {v : Words} {x : Address} {h : Digest}
    (chain : Chain t db k prev past)
    (ok : read prev k i x = some v) (seen : (x,h) ∈ db) :
    Chain t db (k+1) h (past ++ [(x,h)]) := by
  obtain ⟨room,eq⟩ := (exact v x).mp ok
  have isValid := valid (prev := prev) (i := i) room v
  have bind : x = frame _ isValid := Subtype.ext eq
  subst x
  exact .step chain _ isValid rfl rfl (by dsimp only [event]; decide +kernel)
    (by dsimp only [event]; decide +kernel) _ seen

local instance : Fintype E16 := @Fintype.ofFinite E16 M31Tower.finite

variable {I : Type} [Fintype I] {d e : ℕ} {cols : I → E16}
    {dom : Domain cols d e} {cap : e < 87382}

inductive Outcome (P : Type)
  | ask (p : P)
  | finish (zs : List E16) (value : E16) (last : Digest) (j : ℕ) (rest : History)

def push {P : Type} (z : E16) : Outcome P → Outcome P
  | .ask p => .ask p
  | .finish zs v h k rest => .finish (z::zs) v h k rest

def charge (t : Address → Digest) (dom : Domain cols d e) (cap : e < 87382)
    {h : ℕ} (r : Reader Address I (Coeff E16 (h+1))) (v : Coeff E16 (d+1+(h+1))) (w : Words) :=
  probe (scheme codec t) FieldDraw.encode M31Tower.two dom cap r v (w 0) (w 1) (w 2)

def value (w : Words) (z : E16) := (poly (w 0) (w 1) (w 2)).eval z

open Classical in
def scan (t : Address → Digest) (dom : Domain cols d e) (cap : e < 87382) (a : Address) :
    (h : ℕ) → Reader Address I (Coeff E16 h) → Coeff E16 (d+1+h) → E16 →
    Digest → ℕ → ℕ → History → Option (Outcome (Probe (scheme codec t)))
  | 0, _, _, total, c, k, _, more => some (.finish [] total c k more)
  | _+1, _, _, _, _, _, _, [] => none
  | h+1, r, v, total, c, k, i, (x,b)::more => do
    let w ← read c k i x
    if w 0 + w 1 ≠ total then none
    else if more = [] then
      if fieldKey .reduce (u32 i) b (k+1) a then some (.ask (charge t dom cap r v w)) else none
    else do
      let (z,last,j,rest) ← FieldDraw.consume OracleAddress.wire .reduce (u32 i) b (k+1) [] more
      let out ← scan t dom cap a h (next z r) (foldAt (d+1) z h v) (value w z) last j (i+1) rest
      return push z out

structure Placed (g : Grammar t) (tile : Fin 336) (db past : History)
    (dom : Domain cols d e) (cap : e < 87382)
    (h : ℕ) (r : Reader Address I (Coeff E16 h)) (v : Coeff E16 (d+1+h))
    (total : E16) (prev : Digest) (k i : ℕ) : Prop where
  localize : ∀ a, past ⊆ slice (scheme codec t) db a → Visible (scheme codec t) r db a
  install : ∀ more a q, past ++ more ⊆ slice (scheme codec t) db a →
    scan t dom cap a h r v total prev k i more = some (.ask q) →
    Runs (scheme codec t) (slice (scheme codec t) db a) (g tile a (past ++ more)) q

variable {h : ℕ} {r : Reader Address I (Coeff E16 (h+1))} {v : Coeff E16 (d+1+(h+1))}
    {w : Words} {total z : E16} {x : Address} {b last : Digest} {j : ℕ} {used : History}

theorem seen (chain : Chain t db k prev past)
    (inst : Placed g tile db past dom cap (h+1) r v total prev k i)
    (msg : read prev k i x = some w) (sum : w 0 + w 1 = total) (mem : (x,b) ∈ db)
    (rnd : Round .reduce (u32 i) b (k+1) used z last j) (sub : used ⊆ db) :
    Draw (parser g) db (charge t dom cap r v w) FieldDraw.encode z := by
  have before := extend chain msg mem
  apply rnd.record (i := tile) before (label_ok i) sub
  · intro a key visible
    apply inst.install _ a _ visible
    simp [scan,msg,sum,key]
  · intro a y key _
    have ok := FieldDraw.valid .reduce (label_ok i) b key.1
    have eq : a = frame _ ok := Subtype.ext key.2
    subst a
    have vis := TranscriptHistory.visible
      (OracleAddress.path before _ (OracleAddress.linked _ ok t))
    have reader := inst.localize _ (List.append_subset.mp vis).1
    exact visibleRow M31Tower.two dom cap (reader.map RowBindings.halve) _ _ _ _ _ y

theorem advance (inst : Placed g tile db past dom cap (h+1) r v total prev k i)
    (msg : read prev k i x = some w) (sum : w 0 + w 1 = total)
    (rnd : Round .reduce (u32 i) b (k+1) used z last j) :
    Placed g tile db (past ++ [(x,b)] ++ used) dom cap h
      (next z r) (foldAt (d+1) z h v) (value w z) last j (i+1) := by
  constructor
  · intro a loc
    have reader := inst.localize a (List.append_subset.mp (List.append_subset.mp loc).1).1
    exact (reader.map RowBindings.halve).map (CircleSteps.symbol z)
  · intro more a q mem hit
    simp only [List.append_assoc,List.cons_append,List.nil_append] at mem ⊢
    apply inst.install _ a _ mem
    have ne : used ++ more ≠ [] := by simp [rnd.nonempty]
    simp [scan,msg,sum,ne,rnd.read more,hit,push]

/-- Package the dependent row count without guessing future coordinates. -/
inductive Complete (g : Grammar t) (db : History) (dom : Domain cols d e)
    (cap : e < 87382) : (h : ℕ) → Reader Address I (Coeff E16 h) →
    Coeff E16 (d+1+h) → E16 → List E16 → E16 → Prop where
  | ofChecks {zs r v total last} :
      Checks (parser g) db FieldDraw.encode M31Tower.two dom cap zs r v total last →
      Complete g db dom cap zs.length r v total zs last

def Justified (g : Grammar t) (db past more : History)
    (dom : Domain cols d e) (cap : e < 87382)
    (h : ℕ) (r : Reader Address I (Coeff E16 h)) (v : Coeff E16 (d+1+h))
    (total : E16) : Outcome (Probe (scheme codec t)) → Prop
  | .ask q => Replay (parser g) db (Wrong (scheme codec t) db cols e d h r v total) →
      Replay (parser g) db (q.pre db)
  | .finish zs final c j rest => ∃ consumed, more = consumed ++ rest ∧
      Chain t db j c (past ++ consumed) ∧ Complete g db dom cap h r v total zs final

theorem returnStep (fn : Functional db) (safe : ¬ (scheme codec t).Collides db)
    (sum : w 0 + w 1 = total)
    (draw : Draw (parser g) db (charge t dom cap r v w) FieldDraw.encode z)
    {tail : History} {out : Outcome (Probe (scheme codec t))}
    (ok : Justified g db (past ++ [(x,b)] ++ used) tail dom cap h
      (next z r) (foldAt (d+1) z h v) (value w z) out) :
    Justified g db past ((x,b)::(used ++ tail)) dom cap (h+1) r v total (push z out) := by
  subst total
  cases out with
  | ask p =>
    intro err
    apply ok
    obtain ⟨zs,rfl⟩ : ∃ zs : List E16, h = zs.length :=
      ⟨List.replicate h 0, (List.length_replicate ..).symm⟩
    exact RowBindings.step fn safe z zs r v (w 0) (w 1) (w 2) err draw
  | finish zs final c n rest =>
    obtain ⟨consumed,rfl,ch,valid⟩ := ok
    refine ⟨(x,b)::(used ++ consumed),by simp,?_,?_⟩
    · simpa only [List.append_assoc,List.cons_append,List.nil_append] using ch
    · cases valid with
      | ofChecks checks => exact .ofChecks (.bind draw checks)

theorem replay {a : Address} {h : ℕ} {r : Reader Address I (Coeff E16 h)}
    {v : Coeff E16 (d+1+h)} {more : History} {out : Outcome (Probe (scheme codec t))}
    (fn : Functional db) (safe : ¬ (scheme codec t).Collides db)
    (chain : Chain t db k prev past)
    (inst : Placed g tile db past dom cap h r v total prev k i)
    (sub : more ⊆ db) (hit : scan t dom cap a h r v total prev k i more = some out) :
    Justified g db past more dom cap h r v total out := by
  induction h generalizing past more total prev k i out with
  | zero =>
    simp only [scan,Option.some.injEq] at hit
    subst out
    refine ⟨[], rfl, ?_, .ofChecks .endRound⟩
    rwa [List.append_nil]
  | succ h ih =>
    match more with
    | [] => rw [scan] at hit; contradiction
    | (x,b)::more =>
      rw [scan] at hit
      obtain ⟨w,msg,hit⟩ := Option.bind_eq_some_iff.mp hit
      split at hit
      · contradiction
      rename_i good
      have sum : w 0 + w 1 = total := by simpa using good
      split at hit
      · split at hit
        · cases hit
          subst total
          intro err
          exact RowBindings.ready fn safe _ _ _ _ _ err
        · contradiction
      · obtain ⟨⟨z,c,j,tail⟩,read,hit'⟩ := Option.bind_eq_some_iff.mp hit
        obtain ⟨used,rfl,hf,hs,hm⟩ := (FieldDraw.specification _).mp read
        have rnd : Round .reduce (u32 i) b (k+1) used z c j := ⟨hf,hs,hm⟩
        obtain ⟨result,got,eq⟩ := Option.bind_eq_some_iff.mp hit'
        change some (push z result) = some out at eq
        cases eq
        simp only [List.cons_subset,List.append_subset] at sub
        have recd := seen chain inst msg sum sub.1 rnd sub.2.1
        have history := extend_fields (extend chain msg sub.1) (label_ok i) hf sub.2.1
        exact returnStep fn safe sum recd
          (ih history (advance inst msg sum rnd) sub.2.2 got)

/-- A supplied polynomial fixes all three evaluations in that order. -/
inductive Sent :
    ℕ → History → Digest → ℕ → E16 → List E16 → Digest → ℕ → E16 → Prop where
  | nil {i c k total} : Sent i [] c k total [] c k total
  | bind {i c k x b used z h j rest zs last n final} {w : Words} :
      read c k i x = some w →
      Round .reduce (u32 i) b (k+1) used z h j →
      Sent (i+1) rest h j (value w z) zs last n final →
      Sent i ((x,b)::(used ++ rest)) c k (w 0 + w 1) (z::zs) last n final

theorem received {zs : List E16} {final : E16}
    (sent : Sent i used prev k total zs last j final) (a : Address) (tail : History)
    (r : Reader Address I (Coeff E16 zs.length)) (v : Coeff E16 (d+1+zs.length)) :
    scan t dom cap a zs.length r v total prev k i (used ++ tail) =
      some (.finish zs final last j tail) := by
  induction sent with
  | nil => rfl
  | @bind i c k x b used z h j rest zs last n final w msg rnd _ ih =>
    have ne : used ++ (rest ++ tail) ≠ [] := by simp [rnd.nonempty]
    simp [scan,msg,ne,rnd.read (rest ++ tail),ih,push]

theorem unpack {h : ℕ} {zs : List E16} {final : E16}
    {r : Reader Address I (Coeff E16 h)} {v : Coeff E16 (d+1+h)}
    (full : Complete g db dom cap h r v total zs final) (eq : h = zs.length) :
    Checks (parser g) db FieldDraw.encode M31Tower.two dom cap zs (eq ▸ r) (eq ▸ v) total final := by
  cases full with
  | ofChecks checks => exact checks

theorem complete {zs : List E16} {final : E16}
    {r : Reader Address I (Coeff E16 zs.length)} {v : Coeff E16 (d+1+zs.length)}
    (fn : Functional db) (safe : ¬ (scheme codec t).Collides db)
    (chain : Chain t db k prev past)
    (inst : Placed g tile db past dom cap zs.length r v total prev k i)
    (sent : Sent i used prev k total zs last j final) (sub : used ⊆ db) :
    Chain t db j last (past ++ used) ∧
      Checks (parser g) db FieldDraw.encode M31Tower.two dom cap zs r v total final := by
  have hit := received (t := t) (dom := dom) (cap := cap) sent initial [] r v
  rw [List.append_nil] at hit
  obtain ⟨consumed,eq,ch,full⟩ := replay fn safe chain inst sub hit
  rw [List.append_nil] at eq
  cases eq
  exact ⟨ch,unpack full rfl⟩

end
end PcsRows

import VisitorFolds
import ScannedRows

/-! Connect the rank visitor at each position to the actual BF16
grid scan and the input committed in its panel context. -/
namespace ReceiverPanel
open PackingWire MemberScan GroupVisits ReceiverPosition
open JointInputs (Request Grid History Bytes)
open Bf16Grid (Word)
open FrozenDecoder (Reading Source bytes cohort)
open CanonicalPanels (Recorded Anchor)
open VisitorFolds (Native)
noncomputable section
set_option maxHeartbeats 750000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {s : Source} {a : Anchor} {tape : History} {req : Request} {b : Bytes}
    {item : Recorded s a tape req b} {i j : ℕ} {c t : Cursor} {rs : List Record}
    {r : Record} {p : Position}

structure Input (item : Recorded s a tape req b) (i : ℕ) (r : Record) : Prop where
  live : i < req.count
  native : Native r
  row : ∃ (f : Grid) (addr : OracleAddress.Address) (xs : List Word),
    item.context.rows[i]? = some f ∧ b.rows[i]? = some addr ∧
    xs.length = s.k ∧ addr.val = JointFields.rowBits xs ∧ ScannedRows.aligned f xs ∧
    ∀ v ∈ r.visits, v.mask >>> (s.digits+f.digits.val-1) = 0

/-- The mask check uses the width of the scanned input for this position. -/
inductive Calls (item : Recorded s a tape req b) :
    ℕ → Cursor → List Record → Cursor → Prop where
  | stop {c : Cursor} : Calls item req.count c [] c
  | more {i : ℕ} {c u d t : Cursor} {r : Record} {rs : List Record} {xs : List Word}
      {addr : OracleAddress.Address} {f : Grid}
      (live : i < req.count) (field : item.context.rows[i]? = some f)
      (row : b.rows[i]? = some addr) (size : xs.length = s.k)
      (raw : addr.val = JointFields.rowBits xs) (match_grid : ScannedRows.aligned f xs)
      (native : Native r)
      (data : unpack s.rows 1 c u r.ranks)
      (bounded : ∀ k ∈ (codes r).toList, k < s.rows)
      (visits : Visits (buckets (codes r)) (s.digits+f.digits.val-1) 0 none [] u r.visits d)
      (later : Calls item (i+1) d rs t) :
      Calls item i c (r::rs) t

theorem extent {xs : Members} {w : ℕ} {prev : Previous} {seen : List ℕ}
    {vs : List Visit} (calls : Visits xs w i prev seen c vs t) :
    ∀ v ∈ vs, v.mask >>> w = 0 := by
  induction calls with
  | stop => simp
  | more _ _ _ _ fits _ _ _ _ ih =>
    intro v h
    rcases List.mem_cons.mp h with rfl|mem
    · exact fits
    · exact ih v mem

theorem structural (shape : 0 < s.rows ∧ s.rows ≤ 8192) (digits : s.digits ≤ 8)
    (tr : Calls item i c rs t) :
    ReceiverFrame.Trace s.rows c rs t ∧ i + rs.length = req.count ∧
      List.Forall₂ (Input item) (List.range' i rs.length) rs := by
  induction tr with
  | stop => exact ⟨.stop,rfl,by simp⟩
  | @more i c u d t r rs xs addr f live field row size raw matched native data bounded visits _ ih =>
    obtain ⟨body,count,inputs⟩ := ih
    have cap : s.digits+f.digits.val-1 ≤ 15 := by
      obtain ⟨_,_,_,small,_,eq⟩ := matched
      omega
    refine ⟨.more ⟨shape,u,_,cap,data,bounded,visits⟩ body,?_,?_⟩
    · rw [List.length_cons]; omega
    · rw [List.length_cons,List.range'_succ]
      exact .cons ⟨live,native,f,addr,xs,field,row,size,raw,matched,extent visits⟩ inputs

structure Agrees (s : Source) (r : Record) (z : Reading) : Prop where
  ok : Matches s.rows r z.packed
  native : Native r
  ready : FrozenDecoder.ready s z
  fits : ∀ g ∈ z.packed.groups, g.mask >>> (s.digits+z.digits-1) = 0

theorem single (small : req.count ≤ 32) (ok : Matches s.rows r p)
    (observed : Input item i r) :
    ∃ z, FrozenDecoder.read b i p = some z ∧ Agrees s r z := by
  obtain ⟨live,native,f,addr,xs,field,row,size,raw,matched,cap⟩ := observed
  obtain ⟨z,read,packed,_,_,ready,scan,_⟩ := ScannedRows.fromContext item small
    ⟨i,live⟩ p field row size raw matched
  obtain ⟨g,d,seen,_,_,value⟩ := matched
  have digit := congrArg Prod.snd (Option.some.inj (seen.symm.trans scan))
  have digits : z.digits = f.digits.val := digit.symm.trans value.symm
  subst p
  refine ⟨z,read,ok,native,ready,?_⟩
  intro group mem
  rw [ok.groups,List.mem_toArray,List.mem_map] at mem
  obtain ⟨v,present,rfl⟩ := mem
  rw [digits]
  exact cap v present

def event (b : Bytes) (ps : Array Position) (i : ℕ) : Option Reading := do
  let p ← ps[i]?
  FrozenDecoder.read b i p

theorem sequence (small : req.count ≤ 32)
    (ps : Array Position) (offset : ℕ) (positions : List Position)
    (agree : ∀ j p, positions[j]? = some p → ps[offset+j]? = some p)
    (reads : List.Forall₂ (Input item) (List.range' offset rs.length) rs)
    (paired : List.Forall₂ (Matches s.rows) rs positions) :
    ∃ zs, (List.range' offset rs.length).mapM (event b ps) = some zs ∧
      List.Forall₂ (Agrees s) rs zs := by
  induction paired generalizing offset with
  | nil => exact ⟨[],by simp,.nil⟩
  | @cons r p rs positions matching _ ih =>
    rw [List.length_cons,List.range'_succ,List.mapM_cons]
    rw [List.length_cons,List.range'_succ] at reads
    cases reads with
    | cons hd tail =>
      obtain ⟨z,ok,same⟩ := single small matching hd
      have at_head : ps[offset]? = some p := agree 0 p rfl
      have first : event b ps offset = some z := by
        simp only [event,at_head,Option.bind_eq_bind,Option.bind]
        exact ok
      have next : ∀ j q, positions[j]? = some q → ps[offset+1+j]? = some q := by
        intro j q hit
        rw [show offset+1+j = offset+(j+1) by omega]
        exact agree (j+1) q hit
      obtain ⟨zs,run,good⟩ := ih (offset+1) next tail
      exact ⟨z::zs,by rw [first,run];rfl,.cons same good⟩

structure Accepted (item : Recorded s a tape req b) (rs : List Record) : Prop where
  shape : 0 < s.rows ∧ s.rows ≤ 8192
  digits : s.digits ≤ 8
  count : 0 < req.count ∧ req.count ≤ 32
  bytes : b.frame.val.length % 8 = 0
  header : ReceiverFrame.Header (FrozenDecoder.bytes b.frame)
  body : ∃ t, Calls item 0 ⟨FrozenDecoder.bytes b.frame,128⟩ rs t ∧
    t.offset = 8*(FrozenDecoder.bytes b.frame).size

theorem ready {zs : List Reading} (aligned : List.Forall₂ (Agrees s) rs zs) :
    ∀ z ∈ zs, FrozenDecoder.ready s z := by
  induction aligned with
  | nil => simp
  | cons h _ ih =>
    intro z hz
    rcases List.mem_cons.mp hz with rfl|mem
    · exact h.ready
    · exact ih z mem

theorem accepted (tr : Accepted item rs) :
    ∃ zs, cohort s b = some zs ∧ List.Forall₂ (Agrees s) rs zs := by
  obtain ⟨shape,digits,count,octets,header,t,calls,consumed⟩ := tr
  obtain ⟨body,length,inputs⟩ := structural shape digits calls
  rw [Nat.zero_add] at length
  obtain ⟨ps,parsed,paired,size,_⟩ := ReceiverFrame.accepted header count length body consumed
  obtain ⟨zs,run,good⟩ := sequence count.2 ps 0 ps.toList
    (by intro j p mem; simpa using mem) inputs paired
  have nrows := item.inputs.length_eq.trans item.count.symm
  rw [length,← nrows,← List.range_eq_range'] at run
  rw [← nrows] at parsed size
  refine ⟨zs,?_,good⟩
  have all_ready := ready good
  unfold event at run
  simp only [Option.bind_eq_bind,Option.bind] at run
  simp only [cohort,guard,octets,ite_true,Option.bind_eq_bind,Option.bind,Option.pure_def,
    parsed,size,run]
  rw [ite_eq_left all_ready]


end
end ReceiverPanel

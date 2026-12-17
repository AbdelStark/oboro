import TerminalGrammar

/-! Raw digest links under the public recursive root barriers and
interlevel-symbol events. The last state commits its coefficient vector. -/
namespace PcsFrames
open OracleAddress TranscriptHistory HashDependencies
open ExpansionMasks (octets byte scheme shape announce blocks endpoint)
open JointInputs (History Read u32)
open ReachableColumns (get get_at)
open CheckpointCovers (Probe Recorded Visible)
open M31Tower (E16)
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {t : Address → Digest} {db past : History} {k : ℕ} {prev last : Digest}
    {x : Address} {m : Fin 4}

inductive Kind
  | root (level : Fin 4)
  | symbols

namespace Kind

def tag : Kind → List Bool
  | .root m => octets [80,m.val]
  | .symbols => octets ("pcs-interlevel-symbols".toList.map Char.toNat)

def name : Kind → List Bool
  | .root m => if m = 3 then octets ("terminal-fold".toList.map Char.toNat)
               else octets ("interlevel-successor".toList.map Char.toNat)
  | .symbols => []

def offset : Kind → ℕ
  | .root m => if m = 3 then 111 else 118
  | .symbols => 118

variable (b : Kind)
def event (c : Digest) (n : ℕ) (v : Digest) : Event :=
  ⟨c,n+1,b.tag,b.name,List.ofFn v⟩

theorem header : Valid b.tag ∧ Valid b.name ∧
    512 + 64 + 64 + b.tag.length + 64 + b.name.length + 64 = 8*b.offset ∧
    b.offset < 2^16 ∧ b.tag ≠ octets ("indices".toList.map Char.toNat) ∧
    b.tag ≠ octets ("pcs-queries".toList.map Char.toNat) := by
  unfold Valid
  cases b with
  | root m => fin_cases m <;> decide +kernel
  | symbols => decide +kernel

theorem valid (room : k+1 < 2^64) (v : Digest) : (b.event prev k v).valid := by
  refine ⟨room,b.header.1,b.header.2.1,?_⟩
  simp only [event,Valid,List.length_ofFn]
  decide

theorem at_offset (v : Digest) (c : Digest) (n : ℕ) :
    get (b.event c n v).wire b.offset = v := by
  let pre := List.ofFn c ++ u64 (n+1) ++ u64 (b.tag.length / 8) ++ b.tag ++
      u64 (b.name.length / 8) ++ b.name ++ u64 (List.length (List.ofFn v) / 8)
  have size : pre.length = 8 * b.offset := by
    simp only [pre,List.length_append,List.length_ofFn,u64]
    exact b.header.2.2.1
  simpa only [pre,event,Event.wire,sized,List.append_assoc,List.append_nil] using
    get_at _ _ [] size v

def atByte (y : Address) := get y.val b.offset
def check (c : Digest) (n : ℕ) (y : Address) :=
  n+1 < 2^64 ∧ y.val = (b.event c n (b.atByte y)).wire

theorem exact (c : Digest) (n : ℕ) (v : Digest) (y : Address) :
    (b.check c n y ∧ b.atByte y = v) ↔ n+1 < 2^64 ∧ y.val = (b.event c n v).wire := by
  constructor
  · rintro ⟨ok,rfl⟩
    exact ok
  · rintro ⟨room,hw⟩
    have same : b.atByte y = v := by rw [atByte,hw,at_offset]
    exact ⟨⟨room,by rwa [same]⟩,same⟩

theorem extend {y : Address} (chain : Chain t db k prev past)
    (ok : b.check prev k y) (seen : (y,last) ∈ db) :
    Chain t db (k+1) last (past ++ [(y,last)]) := by
  let ev := b.event prev k (b.atByte y)
  have legal : ev.valid := b.valid ok.1 _
  have address : y = frame _ legal := Subtype.ext ok.2
  have tags := b.header.2.2.2.2
  rw [address] at seen ⊢
  exact .step chain ev legal rfl rfl tags.1 tags.2 _ seen

def fetch {P : Type} (y : Address) (next : Address → Read P) : Read P :=
  .lookup (.raw (b.atByte y)) fun v => next v.1

theorem fetched {P : Type} {y : Address} {p : P} {next : Address → Read P} :
    Runs (scheme codec t) db (b.fetch y next) p ↔
      ∃ z, (z,b.atByte y) ∈ db ∧ Runs (scheme codec t) db (next z) p := by
  constructor
  · intro h
    cases h with
    | @lookup _ _ a _ mem ptr cont =>
      have eq : a.2 = b.atByte y := ptr
      exact ⟨a.1,by rw [← eq]; exact mem,cont⟩
  · rintro ⟨z,mem,cont⟩
    exact .lookup mem rfl cont

theorem reached {y z : Address}
    (seen : (y,last) ∈ slice (scheme codec t) db x) (early : (z,b.atByte y) ∈ db) :
    (z,b.atByte y) ∈ slice (scheme codec t) db x :=
  JointInputs.linked seen early b.header.2.2.2.1 rfl

end Kind

/-- Four public levels, byte counts and little-endian source IDs. -/
def descriptor (src level rows cols blowup count : ℕ) :=
  u32 src ++ octets [level,rows,cols,blowup,6] ++ u32 count

def head (src first : ℕ) (level : Fin 3) :=
  octets ("OBORO-PUBLIC-RECURSIVE-V1".toList.map Char.toNat) ++
  octets [0,4,level.val,16] ++
  descriptor src 0 first 18 1 1500 ++ descriptor (src+1) 1 4 14 2 1000 ++
  descriptor (src+2) 2 4 10 2 1000 ++ descriptor (src+3) 3 4 6 2 1000

def finalHead (src : ℕ) :=
  octets ("OBORO-PUBLIC-CIRCLE-TERMINAL-V1".toList.map Char.toNat) ++
  octets [16,3,8,6] ++ u32 (src+3) ++ u32 4 ++ u32 6 ++ u32 1000

def symbolHead (level : Fin 3) (count : ℕ) :=
  octets [level.val,16] ++ u32 4 ++ u64 count

theorem octet_length (l : List ℕ) : (octets l).length = l.length*8 := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    change (byte a ++ octets l).length = _
    rw [List.length_append,ih,byte,List.length_ofFn,List.length_cons]
    omega

theorem headers (src first count : ℕ) (i : Fin 3) :
    (head src first i).length = 8*81 ∧ (finalHead src).length = 8*51 ∧
    (symbolHead i count).length = 8*14 := by
  simp only [head,descriptor,symbolHead,finalHead,List.length_append,octet_length,
    u32,u64,List.length_ofFn,List.length_cons]
  decide +kernel

open ColumnCells (cells)
variable {src first : ℕ} {level : Fin 3} {old new : Digest}

def state (rows weights : List E16) (value : E16) :=
  cells rows ++ cells weights ++ List.ofFn (FieldDraw.wire value)

def transition (src first : ℕ) (level : Fin 3) (old new : Digest) (data : List Bool) :=
  head src first level ++ (List.ofFn old ++ (List.ofFn new ++ data))

theorem pointers (data : List Bool) :
    get (transition src first level old new data) 81 = old ∧
    get (transition src first level old new data) 145 = new := by
  have len := (headers src first 0 level).1
  refine ⟨get_at _ _ _ len old,?_⟩
  have both : (head src first level ++ List.ofFn old).length = 8*145 := by
    rw [List.length_append,len,List.length_ofFn]
  rw [transition,← List.append_assoc]
  exact get_at _ _ _ both new

def terminal (src : ℕ) (old : Digest) (data : List Bool) (z : Fin 64 → E16) :=
  finalHead src ++ (List.ofFn old ++ (data ++ cells (List.ofFn z)))

theorem last_root (data : List Bool) (z : Fin 64 → E16) :
    get (terminal src old data z) 51 = old :=
  get_at _ _ _ (headers src 0 0 0).2.1 old

theorem last_coefficients (data : List Bool) (z : Fin 64 → E16) :
    ColumnCells.parse 64 ((terminal src old data z).drop (8*115+data.length)) = some z := by
  let pre := finalHead src ++ List.ofFn old ++ data
  have len : pre.length = 8*115 + data.length := by
    simp only [pre,List.length_append,List.length_ofFn,(headers src 0 0 0).2.1]
  rw [← len,show terminal src old data z = pre ++ cells (List.ofFn z) by
    simp only [terminal,pre,List.append_assoc],List.drop_left]
  exact (ColumnCells.packed _ _).mpr rfl

theorem symbols {n : ℕ} (vs : Fin n → E16) :
    ColumnCells.parse n ((symbolHead level n ++ cells (List.ofFn vs)).drop (8*14)) = some vs := by
  rw [← (headers 0 0 n level).2.2,List.drop_left]
  exact (ColumnCells.packed _ _).mpr rfl

/-- The state digest is itself a raw link in the recorded barrier.
Both roots then give paths back to every authenticated column. -/
theorem columns {y z : Address} {v root : Digest} {i : ℕ}
    (seen : (y,v) ∈ slice (scheme codec t) db x)
    (raw : (z,(Kind.root m).atByte y) ∈ db)
    (cut : i < 2^16) (loc : get z.val i = root) (source r n : ℕ) :
    Visible (scheme codec t) (ColumnCells.reader OracleAddress.wire source r n root) db x := by
  intro j u run
  have slots : ∀ a, (scheme codec t).inputs a = ReachableColumns.pointers (OracleAddress.wire a) :=
    ExpansionMasks.inputs (c := codec) (t := t) (ExpansionMasks.classify codec)
  refine ReachableColumns.localize _ OracleAddress.wire
    (ColumnCells.leaf OracleAddress.wire source r j.val) slots ?_ run
  rintro ⟨a,b⟩ mem eq
  change b = root at eq
  subst b
  exact JointInputs.linked ((Kind.root m).reached seen raw) mem cut loc

theorem pair {y z : Address} {v : Digest} {data : List Bool}
    (seen : (y,v) ∈ slice (scheme codec t) db x)
    (raw : (z,(Kind.root level.castSucc).atByte y) ∈ db)
    (eq : z.val = transition src first level old new data)
    (r n n' : ℕ) :
    Visible (scheme codec t)
      (ColumnCells.reader OracleAddress.wire (src + level.val) r n old) db x ∧
    Visible (scheme codec t)
      (ColumnCells.reader OracleAddress.wire (src + level.val+1) 16 n' new) db x := by
  have roots := pointers (src := src) (first := first) (level := level)
    (old := old) (new := new) data
  rw [← eq] at roots
  exact ⟨columns seen raw (by decide : 81 < 2^16) roots.1 _ _ _,
    columns seen raw (by decide : 145 < 2^16) roots.2 _ _ _⟩

open OpeningReplay (Queries)
open ExpansionMasks (publicKey)
variable {v : Digest} {q : Queries m} {g : Grammar t} {tile : Fin 336}
    {p : Probe (scheme codec t)} {y : Address}

def address (k : ExpansionMasks.Key) (m : Fin 4) (v : Digest) :=
  frame (announce k m v) (signal_valid k m v)

def KeyAt (m : Fin 4) (v : Digest) (n : ℕ) (x : Address) (k : ExpansionMasks.Key) :=
  publicKey k m ∧ k.val.1.val = n+1 ∧ k.val.2.1 = (if m = 3 then 1 else 0) ∧
  x = address k m v

theorem single {a b : ExpansionMasks.Key} (left : KeyAt m v k x a) (right : KeyAt m v k x b) :
    a = b := by
  apply ExpansionMasks.single (c := codec) (x := x)
  · exact ⟨m,v,left.1,by rw [left.2.2.2]; rfl⟩
  · exact ⟨m,v,right.1,by rw [right.2.2.2]; rfl⟩

open Classical in
def keyOf (m : Fin 4) (v : Digest) (n : ℕ) (x : Address) : Option ExpansionMasks.Key :=
  if yes : ∃ k, KeyAt m v n x k then some yes.choose else none

theorem key_exact {a : ExpansionMasks.Key} :
    keyOf m v k x = some a ↔ KeyAt m v k x a := by
  constructor
  · intro eq
    unfold keyOf at eq
    split at eq
    · rename_i h
      cases eq
      exact h.choose_spec
    · contradiction
  · intro ok
    have yes := Exists.intro _ ok
    rw [keyOf,dite_eq_left yes,single yes.choose_spec ok]

def endAt (t : Address → Digest) (q : Queries m) :=
  endpoint (codec.addr q.key) t (blocks q.key) q.raw

def count (q : Queries m) := q.key.val.1.val + blocks q.key

theorem receipt (chain : Chain t db k prev past)
    (barrier : (Kind.root m).check prev k y) (mem : (y,v) ∈ db)
    (idx : KeyAt m v (k+1) x q.key) (queried : (x,q.raw) ∈ db)
    (run : past ++ [(y,v)] ⊆ slice (scheme codec t) db x →
      Runs (scheme codec t) (slice (scheme codec t) db x)
        (g tile x (past ++ [(y,v)])) p)
    (localTest : (y,v) ∈ slice (scheme codec t) db x →
      p.test db q.raw → p.test (slice (scheme codec t) db x) q.raw) :
    Recorded (parser g) db p q.raw ∧
    Chain t db (count q) (endAt t q) (past ++ [(y,v),(x,q.raw)]) := by
  have before := (Kind.root m).extend chain barrier mem
  obtain ⟨ok,seq,_,rfl⟩ := idx
  have ordered := TranscriptHistory.visible
    (path before _ (OracleAddress.linked (announce q.key m v) (signal_valid q.key m v) t))
  have earlier := ordered (List.mem_append_right _ (List.mem_singleton_self (y,v)))
  refine ⟨recorded before (announce q.key m v) (signal_valid q.key m v) rfl queried
    (run ordered) (localTest earlier),?_⟩
  have next := Chain.query before q.key m ok seq q.raw queried
  rw [List.append_assoc] at next
  exact next

end
end PcsFrames

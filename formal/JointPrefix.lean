import JointInputs
import TableShape

/-! Indexed public BF16 session prefix. Every field probe checks a
completed five-reply prefix. Oracle reads in a reachable slice supply
the model decoder with an immutable list of authenticated bytes. -/
namespace JointPrefix
open OracleAddress TranscriptHistory HashDependencies JointInputs
open ExpansionMasks (octets byte scheme)
open CheckpointCovers (Probe Replay)
noncomputable section

set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {t : Address → Digest} {db past h : History} {k : ℕ} {prev last : Digest}

def ascii (name : String) := octets (name.toList.map Char.toNat)

/-- The root and norm catalog vary with enrollment. -/
inductive Item where
  | single (tag name : String) (data : Option (List Bool))
  | pair (count : ℕ)

def reply := Item.single "data" "reply-cohorts" (some (u64 32)) ::
  (List.replicate 31 (.pair 32) ++ [.pair 31])

def schedule : List Item :=
  [.single "header" "" (some (ascii "OBRO" ++ octets [1,2,2,0] ++ u64 0)),
   .single "data" "public-arithmetic" (some (byte 4)),
   .single "phase1" "registered-digit-codeword" none,
   .single "data" "norm-catalog" none,
   .single "data" "session-replies" (some (u64 5))] ++
    (List.replicate 5 reply).flatten

def count : List Item → ℕ
  | [] => 0
  | .single .. :: rest => 1 + count rest
  | .pair _ :: rest => 2 + count rest

def sizes : List Item → List ℕ
  | [] => []
  | .single .. :: rest => sizes rest
  | .pair n :: rest => n :: sizes rest

theorem frozen : count schedule = 330 ∧ (sizes schedule).length = 160 ∧
    (sizes schedule).sum = 5115 ∧ (sizes schedule).all (· ≤ 32) := by
  decide +kernel

/-- An exact wire check. The existential permits any SHA-512 digest
only in the four designated positions, with no suffix. -/
def One (prev : Digest) (k : ℕ) (tag name : String) (data : Option (List Bool))
    (x : Address) : Prop :=
  ∃ v : Digest,
    let a : Event := ⟨prev,k+1,ascii tag,ascii name,data.getD (List.ofFn v)⟩
    a.valid ∧ a.tag ≠ ascii "indices" ∧ a.tag ≠ ascii "pcs-queries" ∧ x.val = a.wire

theorem append (history : Chain t db k prev past)
    {tag name : String} {data : Option (List Bool)} {x : Address} {v : Digest}
    (seen : One prev k tag name data x) (mem : (x,v) ∈ db) :
    Chain t db (k+1) v (past ++ [(x,v)]) := by
  obtain ⟨u,ok,i,p,eq⟩ := seen
  have hx : x = frame _ ok := Subtype.ext eq
  subst x
  exact .step history _ ok rfl rfl i p v mem

open Classical in
def parse : List Item → Digest → ℕ → History → Option (List Request × Digest)
  | [], prev, _, [] => some ([],prev)
  | .single tag name data :: rest, prev, k, (x,v)::h =>
    if One prev k tag name data x then parse rest v (k+1) h else none
  | .pair n :: rest, prev, k, (x,v)::(y,u)::h => do
    if One prev k "data" "joint-context" none x ∧ One v (k+1) "data" "joint-claims" none y then
      let (rs,last) ← parse rest u (k+2) h
      return (⟨x,y,n⟩::rs,last)
    else none
  | _, _, _, _ => none

variable {items : List Item} {rs : List Request}

theorem checked (history : Chain t db k prev past) (sub : h ⊆ db)
    (ok : parse items prev k h = some (rs,last)) :
    h.length = count items ∧ rs.map Request.count = sizes items ∧
      (∀ r ∈ rs, Visible h r) ∧ Chain t db (k+count items) last (past ++ h) := by
  induction items generalizing k prev past rs h with
  | nil =>
    cases h with
    | nil =>
      simp only [parse,Option.some.injEq,Prod.mk.injEq] at ok
      obtain ⟨rfl,rfl⟩ := ok
      exact ⟨rfl,rfl,by simp, by simpa [count]⟩
    | cons => simp [parse] at ok
  | cons item items ih =>
    cases item with
    | single tag name data =>
      rcases h with _|⟨⟨x,v⟩,h⟩
      · simp [parse] at ok
      rw [parse] at ok
      split at ok
      · next seen =>
        obtain ⟨mem,rest⟩ := List.cons_subset.mp sub
        obtain ⟨len,shape,visible,chain⟩ := ih (append history seen mem) rest ok
        refine ⟨by rw [count,List.length_cons,len,Nat.add_comm],shape,?_,?_⟩
        · intro r hr
          obtain ⟨⟨a,u⟩,⟨b,w⟩⟩ := visible r hr
          exact ⟨⟨a,List.mem_cons_of_mem _ u⟩,⟨b,List.mem_cons_of_mem _ w⟩⟩
        · simpa only [count,List.append_assoc,List.cons_append,List.nil_append,← Nat.add_assoc] using chain
      · cases ok
    | pair n =>
      rcases h with _|⟨⟨x,v⟩,_|⟨⟨y,u⟩,h⟩⟩
      · simp [parse] at ok
      · simp [parse] at ok
      rw [parse] at ok
      split at ok
      · next seen =>
        obtain ⟨hx,hy,rest⟩ := (show (x,v) ∈ db ∧ (y,u) ∈ db ∧ h ⊆ db by
          simpa only [List.cons_subset] using sub)
        obtain ⟨⟨tail,endValue⟩,result,agree⟩ := Option.bind_eq_some_iff.mp ok
        change some (Request.mk x y n :: tail,endValue) = some (rs,last) at agree
        cases agree
        obtain ⟨len,shape,visible,chain⟩ :=
          ih (append (append history seen.1 hx) seen.2 hy) rest result
        refine ⟨by simp only [count,List.length_cons,len]; omega,?_,?_,?_⟩
        · simp only [sizes,List.map_cons,shape]
        · intro r hr
          rcases List.mem_cons.mp hr with rfl | m
          · exact ⟨⟨v,List.mem_cons_self⟩,⟨u,List.mem_cons_of_mem _ List.mem_cons_self⟩⟩
          · obtain ⟨⟨a,l⟩,⟨b,w⟩⟩ := visible r m
            exact ⟨⟨a,List.mem_cons_of_mem _ (List.mem_cons_of_mem _ l)⟩,
              ⟨b,List.mem_cons_of_mem _ (List.mem_cons_of_mem _ w)⟩⟩
        · simpa only [count,List.append_assoc,List.cons_append,List.nil_append,← Nat.add_assoc] using chain
      · cases ok

open Classical in
def check : History → Option (List Request × Digest)
  | (x,v)::log => if x = initial then parse schedule v 0 log else none
  | [] => none

theorem entry (t : Address → Digest) (sub : past ⊆ db) (ok : check past = some (rs,last)) :
    past.length = 331 ∧ Chain t db 330 last past ∧
      rs.length = 160 ∧ (rs.map Request.count).sum = 5115 ∧
      ∀ r ∈ rs, r.count ≤ 32 ∧ Visible past r := by
  rcases past with _|⟨⟨x,v⟩,log⟩
  · simp [check] at ok
  rw [check] at ok
  split at ok
  · next eq =>
    subst x
    obtain ⟨mem,rest⟩ := List.cons_subset.mp sub
    obtain ⟨len,shape,visible,chain⟩ := checked (Chain.start (t := t) mem) rest ok
    obtain ⟨steps,groups,rows,limit⟩ := frozen
    rw [steps] at chain len
    refine ⟨by rw [List.length_cons,len],chain,?_,by rw [shape,rows],?_⟩
    · rw [← shape,List.length_map] at groups
      exact groups
    · intro r hr
      rw [← shape] at limit
      obtain ⟨⟨a,u⟩,⟨b,w⟩⟩ := visible r hr
      exact ⟨of_decide_eq_true (List.all_eq_true.mp limit _ (List.mem_map_of_mem hr)),
        ⟨⟨a,List.mem_cons_of_mem _ u⟩,⟨b,List.mem_cons_of_mem _ w⟩⟩⟩
  · cases ok

/-- A pure parser of the authenticated bytes. It has no database,
future address or suffix as an argument. -/
abbrev Install (t : Address → Digest) :=
  Fin 336 → History → List Bytes → Digest → Option (MixGrammar.Segment t)

def answer {P : Type} : Option P → Read P
  | none => .fail
  | some p => .done p

theorem answered {P : Type} {p : P} {o : Option P} :
    Runs (scheme codec t) db (answer o) p ↔ o = some p := by
  cases o <;> constructor
  · intro h; cases h
  · intro h; cases h
  · intro h; cases h; rfl
  · intro h; cases h; exact .done _

def grammar (build : Install t) : Grammar t :=
  fun i x log =>
    let head := log.take 331
    match check head with
    | none => .fail
    | some (requests,ending) => gather requests fun bs =>
        answer ((build i head bs ending).bind (fun read => read x (log.drop 331)))

variable {i : Fin 336} {build : Install t} {read : MixGrammar.Segment t}
    {bs : List Bytes} {x : Address} {p : Probe (scheme codec t)}

theorem placed (ok : check past = some (rs,last))
    (seen : List.Forall₂ (Attached db) rs bs)
    (ready : build i past bs last = some read) :
    MixGrammar.Placed (grammar build) i db past read := by
  intro more addr probe mem hit
  obtain ⟨sub,_⟩ := List.append_subset.mp mem
  obtain ⟨len,_,_,_,bounds⟩ := entry t sub ok
  have access := localize (t := t) (x := addr) seen (by
    intro r hr
    obtain ⟨small,⟨a,u⟩,⟨b,v⟩⟩ := bounds r hr
    exact ⟨small,⟨⟨a,sub u⟩,⟨b,sub v⟩⟩⟩)
  unfold grammar
  simp only [← len,List.take_left,List.drop_left,ok]
  refine gather_iff.mpr ⟨bs,access,answered.mpr ?_⟩
  rw [ready,Option.bind_some]
  exact hit

/-- In particular, even a parser on an adversarial partial transcript
must have reconstructed a complete, earlier session header and all
input addresses before returning a probe. -/
theorem recognized {log : History} (sub : log ⊆ db)
    (run : Runs (scheme codec t) db (grammar build i x log) p) :
    ∃ past more rs last bs read, log = past ++ more ∧
      check past = some (rs,last) ∧ Chain t db 330 last past ∧
      List.Forall₂ (Attached db) rs bs ∧ build i past bs last = some read ∧
      MixGrammar.Placed (grammar build) i db past read ∧ read x more = some p := by
  unfold grammar at run
  dsimp only at run
  split at run
  · cases run
  · next rs last ok =>
    obtain ⟨bs,seen,result⟩ := gather_iff.mp run
    obtain ⟨read,ready,hit⟩ := Option.bind_eq_some_iff.mp (answered.mp result)
    have head := List.Subset.trans (List.take_subset 331 log) sub
    exact ⟨_,_,rs,last,bs,read,(List.take_append_drop 331 log).symm,ok,
      (entry t head ok).2.1,seen,ready,placed ok seen ready,hit⟩

open TableShape (Model geometry)
open M31Tower (E16)
def zeros (n : ℕ) := List.replicate n (0 : E16)

/-- A table with at least one reported cell different from its
scheduled sum. No entry is a future coordinate. -/
structure Dispute where
  low : ℕ
  high : ℕ
  pos : ℕ
  positions : ℕ
  width : ℕ
  ranks : ℕ
  data : Model positions width (Fin ranks) (geometry (zeros low) (zeros high) (zeros pos))
  wrong : ∃ j, PointGrammar.errors (PointGrammar.indexed (zeros low) (zeros high) (zeros pos)
    data.slot data.sched data.w data.inputs data.rank data.reported 0) j ≠ 0

def Dispute.segment (d : Dispute) (t : Address → Digest) (last : Digest) :=
  TableShape.run (zeros d.low) (zeros d.high) (zeros d.pos) d.data t last 330

abbrev Decode := Fin 336 → History → List Bytes → Option Dispute

def install (t : Address → Digest) (f : Decode) : Install t :=
  fun i head bs last => (f i head bs).map (fun d => d.segment t last)

theorem indexed {f : Decode} {d : Dispute}
    (ok : check past = some (rs,last))
    (seen : List.Forall₂ (Attached db) rs bs)
    (ready : f i past bs = some d) :
    MixGrammar.Placed (grammar (install t f)) i db past (d.segment t last) :=
  placed ok seen (by simp only [install,ready,Option.map_some])

/-- The precondition part of the one-game reduction for the entire
algebraic front end. No assumption about which adversarial prefixes
are presented or which table the deterministic decoder returns. -/
theorem before (f : Decode)
    (path : Prefix (scheme codec t) first (slice (scheme codec t) db x) x h)
    (run : Runs (scheme codec t) (slice (scheme codec t) db x) (grammar (install t f) i x h) p) :
    Replay (parser (grammar (install t f))) db (p.pre db) := by
  have cut := slice_sub (scheme codec t) db x
  have sub := List.Subset.trans (visible path) (List.Subset.trans
    (slice_sub (scheme codec t) _ x) cut)
  obtain ⟨past,more,requests,last,bs,read,rfl,_,history,_,ready,inst,hit⟩ :=
    recognized sub (Runs.grow _ run cut)
  obtain ⟨d,_,rfl⟩ := Option.map_eq_some_iff.mp ready
  exact PointGrammar.before (zeros d.low) (zeros d.high) (zeros d.pos)
    d.data.slot d.data.sched d.data.w d.data.inputs d.data.rank d.data.reported
    history inst d.wrong (List.append_subset.mp sub).2 hit

end
end JointPrefix

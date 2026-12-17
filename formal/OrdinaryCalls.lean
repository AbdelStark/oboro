import LowestWinner

/-! Keeping all non-index preimages on the recorded tape. The exposed
set includes the extra keys of the batched reader even when unused. -/
namespace OrdinaryCalls
open HashDependencies OracleAddress JointInputs
open ExpansionMasks (exposed)
open ReachableColumns (parent salted U32 U64 vzp zeroes)
open Q44Paths
open M31Tower (E16)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {x : Address} {v : Digest} {tape db past : History} {t : Address → Digest}

def Keeps (tape db : History) :=
  ∀ ⦃x v⦄, ¬ exposed codec x → (x,v) ∈ tape → (x,v) ∈ db

theorem on_tape {W : Type} (saved : Expose.Log Address W)
    (j : Fin Calls) (a : Address × Digest × W) :
    Keeps (List.ofFn fun i => saved i a) (retained saved j a) :=
  fun _ _ h m => OracleAddress.keep saved j a h m

theorem sizes (key : exposed codec x) :
    x.val.length = 8*122 ∨ x.val.length = 8*123 ∨ x.val.length = 8*124 := by
  obtain ⟨k,i,h,lt,rfl⟩ := key
  have lab (l : Fin 4) :
      (ExpansionMasks.label l).length = 144 ∨
      (ExpansionMasks.label l).length = 152 ∨
      (ExpansionMasks.label l).length = 160 := by
    fin_cases l <;> decide +kernel
  change (ExpansionMasks.event k i h).wire.length = _ ∨
    (ExpansionMasks.event k i h).wire.length = _ ∨ (ExpansionMasks.event k i h).wire.length = _
  rw [OracleAddress.length]
  have tag : (ExpansionMasks.event k i h).tag.length = 56 := by
    change (JointPrefix.ascii "indices").length = 56
    decide +kernel
  have data : (ExpansionMasks.event k i h).data.length = 8 := List.length_ofFn
  have labels := lab k.val.2.1
  rw [tag,data]
  change 768 + 56 + (ExpansionMasks.label k.val.2.1).length + 8 = _ ∨
    768 + 56 + (ExpansionMasks.label k.val.2.1).length + 8 = _ ∨
    768 + 56 + (ExpansionMasks.label k.val.2.1).length + 8 = _
  omega

theorem wide (bytes : 8*124 < x.val.length) : ¬ exposed codec x := by
  intro key
  have eq := sizes key
  omega

theorem keep_event {a : TranscriptHistory.Event} (ok : a.valid)
    (other : a.tag ≠ JointPrefix.ascii "indices") (eq : x.val = a.wire) :
    ¬ exposed codec x := by
  rintro ⟨k,i,y,lt,rfl⟩
  have same := TranscriptHistory.injective (ExpansionMasks.valid k i y) ok eq
  exact other (congrArg TranscriptHistory.Event.tag same.symm)

theorem chain (keep : Keeps tape db) {n : ℕ} (events : Chain t tape n v past) :
    past ⊆ db := by
  have single {a} (h : a ∈ db) : [a] ⊆ db := by
    intro b hb
    rwa [List.mem_singleton.mp hb]
  induction events with
  | start mem => exact single (keep OracleAddress.disjoint mem)
  | step _ a ok _ _ i p _ mem ih =>
    exact List.append_subset.mpr ⟨ih,single
      (keep (keep_event ok i rfl) mem)⟩
  | query _ k m ok counter y mem ih =>
    exact List.append_subset.mpr ⟨ih,single
      (keep (OracleAddress.query k m _ ok t y).1 mem)⟩

theorem entry (keep : Keeps tape db) {rs : List Request} (sub : past ⊆ tape)
    (ok : JointPrefix.check past = some (rs,v)) : past ⊆ db :=
  chain keep (JointPrefix.entry (fun _ _ => false) sub ok).2.1

theorem node {l r : Digest} (eq : wire x = parent l r) : ¬ exposed codec x := by
  apply wide
  change _ < (wire x).length
  rw [eq,parent,List.length_append,List.length_append,List.length_ofFn,List.length_ofFn]
  omega

theorem leaf {src r : U32} {i : U64} {salt : Digest} {payload : List Bool}
    (eq : wire x = salted src r i salt payload) : ¬ exposed codec x := by
  apply wide
  change _ < (wire x).length
  have tag : (vzp src r i).length = 208 := by
    simp only [vzp,List.length_append,List.length_ofFn]
    rfl
  simp only [eq,salted,List.length_append,List.length_ofFn,zeroes,List.length_replicate,tag]
  omega

theorem symbols {n : ℕ} {level : Fin 3} {vs : Fin n → E16}
    (eq : x.val = PcsSymbols.encoded level vs) : ¬ exposed codec x := by
  intro key
  have ok := sizes key
  rw [eq,PcsSymbols.encoded,List.length_append,(PcsFrames.headers 0 0 n level).2.2,
    ColumnCells.size,List.length_ofFn] at ok
  omega

theorem transition {src first : ℕ} {l : Fin 3} {old new : Digest} {data : List Bool}
    (eq : x.val = PcsFrames.transition src first l old new data) : ¬ exposed codec x := by
  apply wide
  simp only [eq,PcsFrames.transition,List.length_append,List.length_ofFn]
  omega

theorem terminal {src : ℕ} {old : Digest} {data : List Bool} {z : Fin 64 → E16}
    (eq : x.val = PcsFrames.terminal src old data z) : ¬ exposed codec x := by
  apply wide
  simp only [eq,PcsFrames.terminal,List.length_append,List.length_ofFn,ColumnCells.size]
  omega

variable {xs ys : Nodes} {sibs more : Siblings} {n r src : ℕ} {root : Digest}

theorem hashed {l r : Digest} (keep : Keeps tape db)
    (h : Hashed wire tape l r v) : Hashed wire db l r v := by
  obtain ⟨x,seen,eq⟩ := h
  exact ⟨x,keep (node eq) seen,eq⟩

theorem layer (keep : Keeps tape db)
    (run : Layer wire tape xs sibs ys more) : Layer wire db xs sibs ys more := by
  induction run with
  | nil => exact .nil
  | both h _ ih => exact .both (hashed keep h) ih
  | left unpaired h _ ih => exact .left unpaired (hashed keep h) ih
  | right h _ ih => exact .right (hashed keep h) ih

theorem walk (keep : Keeps tape db)
    (run : Walk wire tape n xs sibs ys) : Walk wire db n xs sibs ys := by
  induction run with
  | zero => exact .zero
  | succ h _ ih => exact .succ (layer keep h) ih

theorem base {vals : ℕ → Fin r → M31Tower.F} {js : List ℕ}
    (keep : Keeps tape db) (h : BaseColumns.Bundle tape src n root vals js) :
    BaseColumns.Bundle db src n root vals js := by
  obtain ⟨_,_,_,indices,ok,bound,opened,steps,check⟩ := h
  refine ⟨_,_,_,indices,ok,bound,?_,walk keep steps,check⟩
  intro i v mem
  obtain ⟨x,salt,seen,eq⟩ := opened _ _ mem
  exact ⟨x,salt,keep (leaf eq) seen,eq⟩

theorem extension {vals : ℕ → ColumnCells.Column r} {js : List ℕ}
    (keep : Keeps tape db) (h : ColumnCells.Bundle wire src tape n root vals js) :
    ColumnCells.Bundle wire src db n root vals js := by
  obtain ⟨_,_,_,indices,ok,bound,opened,steps,check⟩ := h.proof
  refine ⟨_,_,_,indices,ok,bound,?_,walk keep steps,check⟩
  intro i v mem
  obtain ⟨x,salt,seen,eq⟩ := opened _ _ mem
  exact ⟨x,salt,keep (leaf eq) seen,eq⟩


theorem compact (keep : Keeps tape db) {m d s : ℕ} {queries : List ℕ}
    {js : Fin m → ℕ} {restore : (Fin r → M31Tower.F) → (Fin d → M31Tower.F)}
    {bs : List Bool} {a : CompactCells.Segment s m r}
    (ok : CompactPaths.Accepted tape src n root queries js restore bs a) :
    CompactPaths.Accepted db src n root queries js restore bs a := by
  obtain ⟨hash,last,opened,steps,finish⟩ := ok.run
  refine ⟨ok.bytes,ok.order,hash,last,?_,walk keep steps,finish⟩
  intro k
  obtain ⟨x,seen,eq⟩ := opened k
  exact ⟨x,keep (leaf eq) seen,eq⟩

/-- Only the tags of rank blocks are needed for the frame lower bound. -/
theorem attached (keep : Keeps tape db) {req : Request} {b : Bytes} {c : Context}
    {height : ℕ} (a : Attached tape req b) (ctx : b.context.val = body c)
    (anchor : 1024 ≤ b.anchor.val.length)
    (rows : ∀ i : Fin b.rows.length, 8*4096*2 ≤ (b.rows.get i).val.length)
    (lo : 1024 ≤ height) (count : 31 ≤ req.count)
    (frame : 8*(16 + req.count*(height/256)) ≤ b.frame.val.length) :
    Attached db req b := by
  have blocks : 4 ≤ height/256 := by omega
  have bound := Nat.mul_le_mul count blocks
  refine ⟨keep (wide ?_) a.context, keep (wide ?_) a.frame,
    keep (wide ?_) a.anchor,a.size,fun i => keep (wide ?_) (a.inputs i)⟩
  · rw [ctx,JointInputs.size]
    omega
  · omega
  · omega
  · have := rows i
    omega

open EmbeddingPaths in
theorem climb (keep : Keeps tape db) {i : ℕ} {a : Digest}
    (proof : Climb tape i a sibs root) : Climb db i a sibs root := by
  induction proof with
  | finish => exact .finish
  | @step i a sibs root b t pin _ ih =>
    obtain ⟨x,seen,eq⟩ := pin
    refine .step ⟨x,keep ?_ seen,eq⟩ ih
    split at eq <;> exact node eq

open EmbeddingPaths in
theorem checked (keep : Keeps tape db) {i : ℕ} {u : Row}
    (ok : Checked tape root i u) : Checked db root i u := by
  obtain ⟨bound,salt,d,digs,depth,⟨x,seen,eq⟩,steps⟩ := ok
  exact ⟨bound,salt,d,digs,depth,⟨x,keep (leaf eq) seen,eq⟩,climb keep steps⟩

open EmbeddingPaths in
theorem registered (keep : Keeps tape db) {w : ℕ → Row}
    (ok : Registered tape root w) : Registered db root w := base keep ok

/-- Replacing an index record by a repeat of slot j introduces no record. -/
theorem subset {W : Type} (saved : Expose.Log Address W)
    (j : Fin Calls) (a : Address × Digest × W) :
    retained saved j a ⊆ List.ofFn fun i => saved i a := by
  intro b mem
  obtain ⟨i,rfl⟩ := List.mem_ofFn.mp mem
  rw [Expose.trimmed]
  split <;> exact List.mem_ofFn.mpr ⟨_,rfl⟩

def Plain (log : History) := ∀ p ∈ log, ¬ exposed codec p.1

theorem transfer {log : History} (keep : Keeps tape db) (small : log ⊆ tape)
    (ordinary : Plain log) : log ⊆ db :=
  fun {_} mem => keep (ordinary _ mem) (small mem)

private theorem nil : Plain [] := by simp [Plain]
private theorem cons {vs : History} (ok : ¬ exposed codec x) (h : Plain vs) :
    Plain ((x,v)::vs) := by
  intro p mem
  rcases List.mem_cons.mp mem with rfl | m
  · exact ok
  · exact h _ m

private theorem append {a b : History} (ha : Plain a) (hb : Plain b) : Plain (a++b) := by
  intro p mem
  exact (List.mem_append.mp mem).elim (ha p) (hb p)

variable {prev last : Digest} {k limit : ℕ} {log : History}

theorem fields {ph : FieldDraw.Phase} {lab : List Bool}
    (ok : TranscriptHistory.Valid lab)
    (h : FieldDraw.Frames wire ph lab prev k log last limit) : Plain log := by
  induction h with
  | nil => exact nil
  | @cons i x h y l out j step eq _ ih =>
    exact cons (keep_event (FieldDraw.valid ph ok h step)
      (by dsimp only [FieldDraw.event]; decide +kernel) eq) ih

theorem mix {I J : Type} [Fintype I] [DecidableEq I] [Fintype J]
    {p : MixGrammar.Plan I J} {a : I → E16} {todo : List I}
    (h : MixGrammar.Sent p a todo log prev k last limit) : Plain log := by
  induction h with
  | nil => exact nil
  | cons r _ ih => exact append (fields (p.valid _) r.frames) ih

theorem word {u : E16} (msg : ProductGrammar.matchWord prev k x = some u) :
    ¬ exposed codec x := by
  obtain ⟨step,eq⟩ := (ProductGrammar.exact_word _ _).mp msg
  exact keep_event (ProductGrammar.message_ok _ _ _ step)
    (by dsimp only [ProductGrammar.message]; decide +kernel) eq

theorem rounds {zs : List E16} {a b : E16}
    (ok : ProductGrammar.Sent log prev k zs a b last limit) : Plain log := by
  induction ok with
  | done => exact nil
  | step h j r _ ih =>
    exact cons (word h) (cons (word j) (append (fields ProductGrammar.label_ok r.frames) ih))

theorem product {e : DecodedProjection.Tile} {claim : Handoff.Claim}
    (ok : CausalEvaluation.Product e prev claim) : Plain claim.log := by
  cases ok with
  | intro b pre used log c h w last out s j m u a r value v y streams msg _ rnd polys endMsg _ =>
    obtain ⟨room,eq⟩ := (PointGrammar.exact _ _).mp msg
    exact append (append (mix streams) (cons
      (keep_event (PointGrammar.message_ok _ _ _ room)
        (by dsimp only [PointGrammar.message]; decide +kernel) eq)
      (append (fields PointGrammar.label_ok rnd.frames) (rounds polys))))
      (cons (keep_event (TerminalGrammar.valid _ _ _ endMsg.1)
        (by dsimp only [TerminalGrammar.message]; decide +kernel) endMsg.2) nil)

theorem scalars {vs : Fin n → E16} {todo : List (Fin n)}
    (ok : PcsMix.Sent vs todo log prev k last limit) : Plain log := by
  induction ok with
  | nil => exact nil
  | cons r _ ih => exact append (fields (PcsMix.valid _) r.frames) ih

theorem rows {i : ℕ} {a b : E16} {zs : List E16}
    (ok : PcsRows.Sent i log prev k a zs last limit b) : Plain log := by
  induction ok with
  | nil => exact nil
  | @bind i c k x b used z h j rest zs last n final w msg r _ ih =>
    obtain ⟨step,eq⟩ := (PcsRows.exact _ _).mp msg
    exact cons (keep_event (PcsRows.valid (prev := c) (i := i) step w)
      (by dsimp only [PcsRows.event]; decide +kernel) eq)
      (append (fields (PcsRows.label_ok _) r.frames) ih)

open LinkedSuffix
open PcsFrames (Kind KeyAt)
open OpeningReplay (State Width)
open RowBindings (Index)

theorem bound {kind : Kind} {bits : List Bool}
    (keep : Keeps tape db) (h : Bound kind tape prev k bits x last)
    (raw : ¬ exposed codec x) : Bound kind db prev k bits x last := by
  obtain ⟨v,y,seen,room,msg,mem⟩ := h.record
  exact ⟨h.preimage,v,y,keep raw seen,room,msg,keep
    (keep_event (kind.valid (prev := prev) room v) kind.header.2.2.2.2.1 msg) mem⟩

theorem announcement {m : Fin 4} {key : ExpansionMasks.Key}
    (ok : KeyAt m prev k x key) : ¬ exposed codec x := by
  rw [ok.2.2.2]
  exact (OracleAddress.query key m prev ok.1 (fun _ _ => false) prev).1

variable {q : Fin 4} {p : SuffixWire.Plan} {d firstRow : ℕ} {l : Fin 3}

theorem reads {source : Source q} {is : List (Index (Width q))} {vs : Fin is.length → E16}
    {data : SuffixWire.Data p}
    (keep : Keeps tape db) (sub : db ⊆ tape)
    (proof : Reads tape src root source data is vs) :
    Reads db src root source data is vs := by
  cases proof with
  | @base s m e layout fn safe b log r out next shape old w matrix all full registered padding
      xs js bs data ok =>
    refine .base (layout := layout) (fun u a v b => fn u (sub a) v (sub b)) ?_
      b log r out next shape root w matrix all (base keep full) registered padding
      xs js bs data (compact keep ok)
    rintro ⟨u,a,v,b,clash⟩
    exact safe ⟨u,sub a,v,sub b,clash⟩
  | later l z zs xs js bs data ok =>
    exact .later l z zs xs js bs data (compact keep ok)

theorem iteration {a : State Address E16 l.castSucc (d+1+4)} {parcel : SuffixWire.Step p}
    {b : State Address E16 l.succ (d+1)}
    (keep : Keeps tape db) (sub : db ⊆ tape)
    (ev : Iteration tape tape src firstRow l root a prev k parcel b last limit) :
    Iteration tape db src firstRow l root a prev k parcel b last limit := by
  cases ev with
  | intro q xs vs β zs value z x w v out h c stop j limit used log rows weights
      barrier idx queried draw inputs symbols mix polys check mem =>
    exact .intro q xs vs β zs value z x w v out h c last j limit used log rows weights
      (bound keep barrier (transition barrier.preimage)) idx
      (keep (announcement idx) queried) draw (reads keep sub inputs)
      (bound keep symbols (OrdinaryCalls.symbols symbols.preimage))
      mix polys check (transfer keep mem (append (scalars (SuffixWire.batch mix))
        (OrdinaryCalls.rows (SuffixWire.steps polys check))))

theorem finish {a : State Address E16 3 6} {coeff : ColumnCells.Column 64}
    {data : SuffixWire.Data p} (keep : Keeps tape db) (sub : db ⊆ tape)
    (ev : Terminal tape tape src root a prev k coeff data) :
    Terminal tape db src root a prev k coeff data := by
  cases ev with
  | intro q xs out z x v rows weights nr nw barrier idx queried draw check vs inputs symbols =>
    exact .intro q xs out z x v rows weights nr nw
      (bound keep barrier (terminal barrier.preimage))
      idx (keep (announcement idx) queried) draw check vs (reads keep sub inputs) symbols

theorem suffix {a b c e : SuffixWire.Plan}
    {initial : PcsReplay.Initial} {u : SuffixWire.Body a b c e}
    (keep : Keeps tape db) (sub : db ⊆ tape)
    (ok : Checked tape tape src firstRow root initial prev k u) :
    Checked tape db src firstRow root initial prev k u := by
  obtain ⟨_,_,_,_,_,_,_,_,_,h,i,j,k⟩ := ok
  exact ⟨_,_,_,_,_,_,_,_,_,iteration keep sub h,iteration keep sub i,
    iteration keep sub j,finish keep sub k⟩

def Panel (tape : History) (r : Request) (b : Bytes) :=
  Attached tape r b ∧ (∃ c, b.context.val = body c) ∧ 1024 ≤ b.anchor.val.length ∧
  (∀ i : Fin b.rows.length, 8*4096*2 ≤ (b.rows.get i).val.length) ∧
  31 ≤ r.count ∧ ∃ height, 1024 ≤ height ∧ 8*(16+r.count*(height/256)) ≤ b.frame.val.length

theorem panels {rs : List Request} {bs : List Bytes}
    (keep : Keeps tape db) (h : List.Forall₂ (Panel tape) rs bs) :
    List.Forall₂ (Attached db) rs bs := by
  induction h with
  | nil => exact .nil
  | cons h _ ih =>
    obtain ⟨a,⟨c,ctx⟩,anchor,rows,count,height,lo,frame⟩ := h
    exact .cons (attached keep a ctx anchor rows lo count frame) ih

/-- All premises about membership refer to the untrimmed log. Only the
index draws require the untrimmed log in the resulting certificate. -/
theorem verified {ids : IndexedParser.SourceId} {tile : Fin 336}
    {rs : List Request} {bs : List Bytes} {e : DecodedProjection.Tile}
    {f : DecodedProjection.DecodeTile} {claim : Handoff.Claim}
    {a b c g : SuffixWire.Plan} {u : SuffixWire.Body a b c g}
    (keep : Keeps tape db) (sub : db ⊆ tape)
    (start : past ⊆ tape) (ok : JointPrefix.check past = some (rs,prev))
    (seen : List.Forall₂ (Panel tape) rs bs)
    (data : f tile past bs = some e)
    (msg : CausalEvaluation.Product e prev claim) (mem : claim.log ⊆ tape)
    (endProof : Checked tape tape (ids tile) firstRow root
      claim.initial claim.digest claim.seq u) :
    CausalEvaluation.VerifiedTile ids f tape db e :=
  ⟨tile,past,rs,prev,bs,claim,entry keep start ok,ok,panels keep seen,data,msg,
    transfer keep mem (product msg),opening (suffix keep sub endProof)⟩

end
end OrdinaryCalls

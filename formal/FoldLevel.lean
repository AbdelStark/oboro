import FoldEvents

/-! Connect the receiver's column reads, raw hash inputs and local
arithmetic checks to a chronological scan of a recursive level. -/
namespace FoldLevel
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (fits log)
open JointInputs (History)
open HashDependencies (Digest)
open M31Tower (E16)
open OracleAddress (Address)
open OpeningReplay (State Width points)
open RowBindings (Index coded)
open LinkedSuffix (Reads advance Iteration Terminal)
open SuffixWire (Step Data triples)
open ColumnCells (Column)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {db : History} {src first d : ℕ} {m : Fin 3} {old : Digest}
    {p : SuffixWire.Plan} {h last : Block} {n k : ℕ} {l t : Tape}

structure Work (db : History) (src first : ℕ) (m : Fin 3) (old : Digest)
    (a : State Address E16 m.castSucc (d+1+4)) (parcel : Step p) where
  xs : List (Index (Width m.castSucc))
  vs : Fin xs.length → E16
  β : Fin xs.length → E16
  zs : Fin 4 → E16
  value : E16
  z : Address
  w : Address
  root : Block
  symbols : Block
  rows : List E16
  weights : List E16
  barrier : z.val = PcsFrames.transition src first m old parcel.1
    (PcsFrames.state rows weights a.value)
  bound : (z,digest root) ∈ db
  inputs : Reads db src old a.src parcel.2.1 xs vs
  cells : w.val = PcsSymbols.encoded m vs
  hashed : (w,digest symbols) ∈ db
  check : SuffixWire.run (PcsLevel.running a.value vs β)
    (List.ofFn (triples parcel.2.2)) (points zs) = some value

variable {a : State Address E16 m.castSucc (d+1+4)} {parcel : Step p}

def data (r : Work db src first m old a parcel) : FoldStream.Step :=
  ⟨r.root,r.symbols,FoldEvents.weights r.β (List.finRange _),
    FoldEvents.rows (List.ofFn (triples parcel.2.2)) (points r.zs)⟩

def next (r : Work db src first m old a parcel) :=
  advance a src r.z r.xs r.β r.zs r.value

theorem level (r : Work db src first m old a parcel) (room : fits l) (sub : log l ⊆ db)
    (ok : FoldStream.level m (data r) h n l = some (r.xs.map Fin.val,last,k,t)) :
    fits t ∧ log t ⊆ db ∧ l.length+n = k+t.length ∧
    Iteration db db src first m old a (digest h) n parcel (next r) (digest last) k := by
  obtain ⟨_,_,b,i,s,c,j,u,e,q,y,read,symbol,batch,polys⟩ := FoldStream.consumed ok
  obtain ⟨rs,ss,sz,Q,x,v,root,idx,asked,draw,count⟩ :=
    FoldReads.queried room sub r.barrier r.bound read
  obtain ⟨ru,su,sz',rfl,syms⟩ := FoldReads.symbols rs ss r.cells r.hashed symbol
  obtain ⟨ry,front,split,seq,_,mix⟩ :=
    FoldEvents.scalars r.β _ (FoldEvents.ordered _) ru batch
  obtain ⟨rt,back,eq,counter,_,steps⟩ :=
    FoldEvents.events (List.ofFn (triples parcel.2.2)) (points r.zs)
      (by rw [List.length_ofFn];rfl) ry polys
  rw [eq,← List.append_assoc] at split
  rw [split] at su
  obtain ⟨both,rest⟩ := List.append_subset.mp su
  have length := congrArg List.length split
  simp only [log,List.length_map,List.length_append] at length
  subst i
  refine ⟨rt,rest,by omega,?_⟩
  exact .intro Q r.xs r.vs r.β r.zs r.value r.z x r.w v (digest b) (digest c) (digest e)
    (digest last) q k front back r.rows r.weights root idx asked draw r.inputs syms mix steps r.check both

structure End (db : History) (src : ℕ) (old : Digest)
    (a : State Address E16 3 6) (coeff : Column 64) (parcel : Data p) where
  xs : List (Index (Width 3))
  z : Address
  root : Block
  rows : List E16
  weights : List E16
  nr : rows.length = 16
  nw : weights.length = 64
  barrier : z.val = PcsFrames.terminal src old (PcsFrames.state rows weights a.value) coeff
  bound : (z,digest root) ∈ db
  check : a.value = IndexedSteps.dot a.weights coeff
  vs : Fin xs.length → E16
  inputs : Reads db src old a.src parcel xs vs
  cells : ∀ i, vs i = coded PublicCircle.embed (Width 3) 6 coeff (xs.get i)

theorem finish {state : State Address E16 3 6} {coeff : Column 64} {s : Data p}
    (r : End db src old state coeff s) (room : fits l) (sub : log l ⊆ db)
    (ok : FoldStream.read 3 r.root h n l = some (r.xs.map Fin.val,last,k,[])) :
    l.length+n = k ∧ Terminal db db src old state (digest h) n coeff s := by
  obtain ⟨_,_,sz,Q,x,v,root,idx,asked,draw,_⟩ :=
    FoldReads.queried room sub r.barrier r.bound ok
  exact ⟨sz,.intro Q r.xs (digest last) r.z x v r.rows r.weights r.nr r.nw
    root idx asked draw r.check r.vs r.inputs r.cells⟩

variable {p₀ p₁ p₂ p₃ : SuffixWire.Plan} {u : SuffixWire.Body p₀ p₁ p₂ p₃}
    {initial : PcsReplay.Initial}

structure Workload (db : History) (src first : ℕ) (old : Digest)
    (initial : PcsReplay.Initial) (u : SuffixWire.Body p₀ p₁ p₂ p₃) where
  a : Work db src first 0 old (d := 13) initial u.1
  b : Work db src first 1 u.1.1 (d := 9) (next a) u.2.1
  c : Work db src first 2 u.2.1.1 (d := 5) (next b) u.2.2.1
  e : End db src u.2.2.1.1 (next c) u.2.2.2.1 u.2.2.2.2

def scanned (db : History) (src first : ℕ) (old : Digest) (initial : PcsReplay.Initial)
    (u : SuffixWire.Body p₀ p₁ p₂ p₃) (h : Block) (n : ℕ) (l : Tape) (last : Block) (k : ℕ) :=
  ∃ w : Workload db src first old initial u,
    FoldStream.check (data w.a) (data w.b) (data w.c) w.e.root h n l =
      some ([w.a.xs.map Fin.val,w.b.xs.map Fin.val,w.c.xs.map Fin.val,w.e.xs.map Fin.val],last,k)

theorem complete (room : fits l) (sub : log l ⊆ db)
    (ok : scanned db src first old initial u h n l last k) :
    l.length+n = k ∧ LinkedSuffix.Checked db db src first old initial (digest h) n u := by
  obtain ⟨w,check⟩ := ok
  obtain ⟨v,i,s,y,j,t,z,f,r,one,two,three,endRead⟩ := FoldStream.connected check
  obtain ⟨rs,ss,sz₁,step₁⟩ := level w.a room sub one
  obtain ⟨rt,st,sz₂,step₂⟩ := level w.b rs ss two
  obtain ⟨rr,sr,sz₃,step₃⟩ := level w.c rt st three
  obtain ⟨sz₄,done⟩ := finish w.e rr sr endRead
  exact ⟨by omega,next w.a,next w.b,next w.c,digest v,digest y,digest z,i,j,f,
    step₁,step₂,step₃,done⟩

end
end FoldLevel

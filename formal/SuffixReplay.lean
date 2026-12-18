import SuffixStream
import ParcelReplay

/-! Recover the exact typed PCS suffix from the executable reader.
All four path checks refer to the parcels consumed from this byte array. -/
namespace SuffixReplay
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (log)
open WireOctets (view)
open JointInputs (History)
open M31Tower (E16)
open CellReplay (layout)
open SuffixStream (Trace)
open SuffixWire (Code Step Data Body)
open IndexStream (width)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {m n h src : ℕ} {u z : Block} {b t : ByteArray} {db : History}
    {k : Fin 4} {e : Trace}

theorem scalar (w : Block) (ok : ∀ x ∈ FieldStream.words w, x < 2147483647) :
    ∃ z, digest w = FieldDraw.wire z := by
  have canon : FieldDraw.Canonical (FieldStream.words w) := ⟨List.length_ofFn,ok⟩
  let z := FieldDraw.join (FieldDraw.vector _ canon)
  have read : ChallengeFrames.read w.val = some z := by
    rw [ChallengeFrames.read,dite_eq_left w.property]
    change FieldDraw.decode (FieldStream.words w) = _
    rw [FieldDraw.decode,dite_eq_left canon]
  exact ⟨z,List.ofFn_injective ((ChallengeFrames.block w).symm.trans (ChallengeFrames.wire read))⟩

theorem vector (ok : SuffixStream.vector m b = some t) :
    ∃ zs, view b = (SuffixWire.vector m).encode zs ++ view t := by
  obtain ⟨room,parts,each⟩ := SuffixStream.fields ok
  let entries := ParcelStream.blocks b 0 m room
  have one (i : Fin m) : ∃ w, digest (entries i) = FieldDraw.wire w :=
    scalar (entries i) (each i)
  choose zs eq using one
  refine ⟨zs,?_⟩
  have wire : view (b.extract 0 (0+m*64)) =
      (SuffixWire.vector m).encode zs := by
    rw [← ParcelReplay.rejoin b 0 m room,CellReplay.blocks,List.map_ofFn]
    change (List.ofFn (digest ∘ entries)).flatMap List.ofFn =
      (List.ofFn zs).flatMap (fun x => List.ofFn (FieldDraw.wire x))
    have same : digest ∘ entries = FieldDraw.wire ∘ zs := funext eq
    rw [same,← List.map_ofFn,List.flatMap_map]
  exact (congrArg view parts).trans (by rw [WireOctets.append,wire])

theorem rooted (ok : SuffixStream.root b = some (z,t)) :
    view b = SuffixWire.root.encode (digest z) ++ view t := by
  rw [SuffixStream.rooted ok,WireOctets.append,ChallengeFrames.block]
  rfl

def plan (a : BaseColumns.Shape h) (k : Fin 4) (e : Trace) :=
  ParcelReplay.plan (layout a) (width k) e.draws

def Logged (db : History) (e : Trace) := log e.leaves ⊆ db ∧ log e.parents ⊆ db

def Bound (db : History) (src : ℕ) (a : BaseColumns.Shape h) (k : Fin 4)
    (r : FieldPrefix.Digest) (e : Trace) (v : Data (plan a k e)) : Prop :=
  e.draws.length = 8*IndexStream.whole k + IndexStream.tail k ∧
  ∃ js, CompactPaths.Accepted db (src+k.val) (width k) r (FoldStream.plan e.draws)
    js a.cell ((SuffixWire.parcel (plan a k e)).encode v) v

theorem parcel (a : BaseColumns.Shape h) (seen : Logged db e)
    (ok : SuffixStream.part (layout a) src k u e b = some t) :
    ∃ v, view b = (SuffixWire.parcel (plan a k e)).encode v ++ view t ∧
      Bound db src a k (digest u) e v := by
  obtain ⟨part,p,rfl,good,count⟩ := SuffixStream.parcel ok
  obtain ⟨data,auth⟩ := ParcelReplay.accepted a seen.1 seen.2 good
  have same := CompactCells.partition.mp auth.bytes
  refine ⟨data,?_,count,(fun i => (p.cols i).index),?_⟩
  · rw [WireOctets.append,same]
    rfl
  · rw [same] at auth
    exact auth

theorem step {i : Fin 3} (a : BaseColumns.Shape h) (seen : Logged db e)
    (ok : SuffixStream.step (layout a) src i u e b = some (z,t)) :
    ∃ v, view b = (SuffixWire.step (plan a i.castSucc e)).encode v ++ view t ∧
      v.1 = digest z ∧ Bound db src a i.castSucc (digest u) e v.2.1 := by
  obtain ⟨x,y,start,next,last⟩ := SuffixStream.stepped ok
  obtain ⟨data,eq,bound⟩ := parcel a seen next
  obtain ⟨zs,fields⟩ := vector last
  refine ⟨(digest z,data,zs),?_,rfl,bound⟩
  rw [rooted start,eq,fields]
  simp only [SuffixWire.step,SuffixWire.pair,List.append_assoc]

abbrev Plans (a : BaseColumns.Shape h) (p q r s : Trace) :=
  Body (plan a 0 p) (plan CellReplay.folded 1 q) (plan CellReplay.folded 2 r)
    (plan CellReplay.folded 3 s)

def code (a : BaseColumns.Shape h) (p q r s : Trace) :=
  SuffixWire.body (plan a 0 p) (plan CellReplay.folded 1 q) (plan CellReplay.folded 2 r)
    (plan CellReplay.folded 3 s)

structure Linked (db : History) (src : ℕ) (u : Block) (a : BaseColumns.Shape h)
    (p q r s : Trace) (v : Plans a p q r s) : Prop where
  first  : Bound db src a 0 (digest u) p v.1.2.1
  second : Bound db src CellReplay.folded 1 v.1.1 q v.2.1.2.1
  third  : Bound db src CellReplay.folded 2 v.2.1.1 r v.2.2.1.2.1
  last   : Bound db src CellReplay.folded 3 v.2.2.1.1 s v.2.2.2.2

variable {p q r s : Trace}

theorem suffix (a : BaseColumns.Shape h) (hp : Logged db p) (hq : Logged db q)
    (hr : Logged db r) (hs : Logged db s)
    (ok : SuffixStream.suffix (layout a) src u p q r s b = some ()) :
    ∃ v, (code a p q r s).read (view b) = some v ∧ Linked db src u a p q r s v := by
  obtain ⟨f,x,g,y,z,w,v,first,second,third,last,done⟩ := SuffixStream.finished ok
  obtain ⟨a₁,one,h₁,b₁⟩ := step a hp first
  obtain ⟨a₂,two,h₂,b₂⟩ := step CellReplay.folded hq second
  obtain ⟨a₃,three,h₃,b₃⟩ := step CellReplay.folded hr third
  obtain ⟨zs,vec⟩ := vector last
  obtain ⟨d,four,b₄⟩ := parcel CellReplay.folded hs done
  refine ⟨(a₁,a₂,a₃,zs,d),?_,b₁,?_,?_,?_⟩
  · apply ((code a p q r s).exact _ _).mpr
    have empty : view ByteArray.empty = [] := rfl
    rw [one,two,three,vec,four,empty,List.append_nil]
    rfl
  · change Bound db src CellReplay.folded 1 a₁.1 q a₂.2.1
    rwa [h₁]
  · change Bound db src CellReplay.folded 2 a₂.1 r a₃.2.1
    rwa [h₂]
  · change Bound db src CellReplay.folded 3 a₃.1 s d
    rwa [h₃]

theorem pairs {xs : List E16} (len : xs.length = 2*n+1) :
    ∃ parts, OpeningWire.split xs = some parts := by
  induction n generalizing xs with
  | zero =>
    match xs with
    | [] => contradiction
    | [a] => exact ⟨_,rfl⟩
    | _::_::_ => simp at len
  | succ n ih =>
    match xs with
    | [] => simp at len
    | [_] => simp at len
    | x::y::more =>
      simp only [List.length_cons] at len
      obtain ⟨⟨ps,v⟩,split⟩ := ih (xs := more) (by omega)
      rw [OpeningWire.split,split]
      exact ⟨_,rfl⟩

theorem fields {xs : List E16} (len : xs.length = OpeningWire.count n) :
    ∃ f : OpeningWire.Payload, f.pairs.length = n ∧ xs = OpeningWire.Payload.fields f := by
  have first : (xs.take 29).length = 29 := by
    rw [List.length_take,len,OpeningWire.count,min_eq_left (by omega)]
  have valid : ∃ f, OpeningWire.parse xs = some f := by
    obtain ⟨⟨ps,v⟩,ok⟩ := pairs (n := n) (xs := xs.drop 29)
      (by rw [List.length_drop,len,OpeningWire.count]; omega)
    rw [OpeningWire.parse,dite_eq_left first,ok]
    exact ⟨_,rfl⟩
  obtain ⟨f,ok⟩ := valid
  have eq := OpeningWire.parsed ok
  rw [eq,OpeningWire.fieldCount,OpeningWire.count,OpeningWire.count] at len
  exact ⟨f,by omega,eq⟩

theorem header (size : ℕ) :
    view (SuffixStream.header size) = OpeningWire.header size := by
  rw [SuffixStream.header,WireOctets.append,ChallengeFrames.uint size,OpeningWire.header]
  congr 1

theorem front {body : ByteArray} (start : SuffixStream.start b = some body)
    (ok : SuffixStream.vector (OpeningWire.count n) body = some t) :
    ∃ f, OpeningWire.decode n (view b) = some (f,view t) := by
  obtain ⟨beginning,room⟩ := SuffixStream.started start
  obtain ⟨values,take⟩ := vector ok
  obtain ⟨f,arity,eq⟩ := fields (n := n) (xs := List.ofFn values) List.length_ofFn
  change view body = OpeningWire.words (List.ofFn values) ++ view t at take
  rw [eq] at take
  have len : (OpeningWire.words f.fields ++ view t).length / 8 = body.size := by
    rw [← take,WireOctets.size,Nat.mul_div_cancel_left _ (by decide)]
  have wire : view b = OpeningWire.encode f (view t) := by
    rw [beginning,WireOctets.append,header]
    simp only [OpeningWire.encode,len,take]
  refine ⟨f,?_⟩
  rw [wire,← arity]
  apply OpeningWire.decode_encode
  · rw [WireOctets.size,Nat.mul_mod_right]
  · rwa [len]

theorem checked (a : BaseColumns.Shape h) (hp : Logged db p) (hq : Logged db q)
    (hr : Logged db r) (hs : Logged db s)
    (ok : SuffixStream.check n (layout a) src u p q r s b = some ()) :
    ∃ f tail v, OpeningWire.decode n (view b) = some (f,tail) ∧
      (code a p q r s).read tail = some v ∧ Linked db src u a p q r s v := by
  obtain ⟨body,t,start,values,last⟩ := SuffixStream.checked ok
  obtain ⟨f,pre⟩ := front (n := n) start values
  obtain ⟨v,read,link⟩ := suffix a hp hq hr hs last
  exact ⟨f,view t,v,pre,read,link⟩

end
end SuffixReplay

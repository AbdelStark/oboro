import ParcelWork

/-! A complete opening read with ordered draws from the same fold scan.
Arithmetic checks and oracle membership are explicit. No column values,
path splits, query lists or segment lengths are supplied separately. -/
namespace DrawReplay
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (fits log)
open JointInputs (History)
open HashDependencies (Digest)
open M31Tower (E16)
open SuffixStream (Trace)
open SuffixReplay (Linked Logged Plans)
open SuffixWire (Step Data)
open ParcelWork (Level Final first later work finish mapped)
open FoldLevel (next)
open DrawStream (Draws Path trace)
open WireOctets (view)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {db : History} {src start : ℕ} {u : Block}
    {d : DecodedProjection.Tile} {b : CausalEvaluation.Coordinates d}
    {shape : BaseColumns.Shape b.hi.length}
    {p q r s : Trace} {v : Plans shape p q r s}
    {hist : History} {z : E16} {out : Digest} {n : ℕ}
    {reg : ParcelInputs.Registered db src b shape (digest u)}
    {link : Linked db src u shape p q r s v}

def Equations (start : ℕ) (reg : ParcelInputs.Registered db src b shape (digest u))
    (hist : History) (z : E16) (out : Digest) (n : ℕ)
    (link : Linked db src u shape p q r s v)
    (sa sb sc : FoldStream.Step) (root : Block) : Prop :=
  ∃ (a : Level start 0 (size := 13) (p := SuffixReplay.plan shape 0 p)
      (b.report hist z out n).initial v.1 (first reg hist z out n link.first))
    (c : Level start 1 (size := 9) (p := SuffixReplay.plan CellReplay.folded 1 q)
      (next (work a)) v.2.1 (later (work a) link.second))
    (e : Level start 2 (size := 5) (p := SuffixReplay.plan CellReplay.folded 2 r)
      (next (work c)) v.2.2.1 (later (work c) link.third))
    (f : Final (p := SuffixReplay.plan CellReplay.folded 3 s)
      (next (work e)) v.2.2.2.1 v.2.2.2.2 (later (work e) link.last)),
    FoldLevel.data (work a) = sa ∧ FoldLevel.data (work c) = sb ∧
    FoldLevel.data (work e) = sc ∧ f.root = root

variable {sa sb sc : FoldStream.Step} {root h last : Block} {l : Tape} {i k : ℕ}

theorem order (ans : Equations start reg hist z out n link sa sb sc root)
    (ok : FoldStream.check sa sb sc root h i l =
      some ([FoldStream.plan p.draws,FoldStream.plan q.draws,FoldStream.plan r.draws,
        FoldStream.plan s.draws],last,k)) :
    FoldLevel.scanned db src start (digest u) (b.report hist z out n).initial v h i l last k := by
  obtain ⟨a,c,e,f,rfl,rfl,rfl,rfl⟩ := ans
  refine ⟨⟨work a,work c,work e,finish f⟩,?_⟩
  rw [← mapped link.first,← mapped link.second,← mapped link.third,← mapped link.last] at ok
  exact ok

theorem checked (start : ℕ) (reg : ParcelInputs.Registered db src b shape (digest u))
    (hist : History) (z : E16) {rounds : ℕ} {body : ByteArray} {ds : Draws}
    {pa pb pc pd : Path} (room : fits l) (sub : log l ⊆ db)
    (hp : Logged db (trace ds.a pa)) (hq : Logged db (trace ds.b pb))
    (hr : Logged db (trace ds.c pc)) (hs : Logged db (trace ds.d pd))
    (ok : DrawStream.check sa sb sc root h i l rounds (CellReplay.layout shape)
      src u pa pb pc pd body = some (ds,last,k)) :
    let a := trace ds.a pa
    let c := trace ds.b pb
    let e := trace ds.c pc
    let f := trace ds.d pd
    ∃ header tail v, OpeningWire.decode rounds (view body) = some (header,tail) ∧
      (SuffixReplay.code shape a c e f).read tail = some v ∧
      ∃ link : Linked db src u shape a c e f v,
        Equations start reg hist z (digest h) i link sa sb sc root →
        l.length+i = k ∧
        view body = OpeningWire.encode header ((SuffixReplay.code shape a c e f).encode v) ∧
        QueryFrames.Opening db db src (b.report hist z (digest h) i).initial (digest h) i := by
  obtain ⟨_,fold,read⟩ := DrawStream.joined ok
  obtain ⟨header,tail,v,front,back,link⟩ := SuffixReplay.checked shape hp hq hr hs read
  refine ⟨header,tail,v,front,back,link,?_⟩
  intro ans
  obtain ⟨len,yes⟩ := FoldLevel.complete room sub (order ans fold)
  exact ⟨len,LinkedSuffix.accepted front back yes⟩

end
end DrawReplay

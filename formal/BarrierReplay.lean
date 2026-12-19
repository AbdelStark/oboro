import BarrierLevel

/-! A byte-checked recursive state for every query level. The exact
weight vector advances with the checked column reads and fold draws.
The recorded answers and the field arithmetic remain explicit. -/
namespace BarrierReplay
open BarrierLevel (Evaluation Terminal high folded level)
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (fits log)
open JointInputs (History)
open HashDependencies (Digest)
open M31Tower (E16)
open SuffixStream (Trace)
open SuffixReplay (Linked Logged Plans)
open SuffixWire (Step Data)
open ParcelWork (first later work)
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


def Recorded (hash : QueryStream.Hash) (start : ℕ) (reg : ParcelInputs.Registered db src b shape (digest u))
    (hist : History) (z : E16) (out : Digest) (n : ℕ)
    (link : Linked db src u shape p q r s v)
    (sa sb sc : FoldStream.Step) (root : Block) (calls : Tape) : Prop :=
  ∃ (a : Evaluation hash start 0 (size := 13) (p := SuffixReplay.plan shape 0 p)
      (b.report hist z out n).initial v.1 (first reg hist z out n link.first)
      (high b shape) sa)
    (c : Evaluation hash start 1 (size := 9) (p := SuffixReplay.plan CellReplay.folded 1 q)
      (next (work (level a))) v.2.1 (later (work (level a)) link.second)
      (folded a.zs) sb)
    (e : Evaluation hash start 2 (size := 5) (p := SuffixReplay.plan CellReplay.folded 2 r)
      (next (work (level c))) v.2.2.1 (later (work (level c)) link.third)
      (folded c.zs) sc)
    (f : Terminal hash (p := SuffixReplay.plan CellReplay.folded 3 s)
      (next (work (level e))) v.2.2.2.1 v.2.2.2.2
      (later (work (level e)) link.last) e.zs root),
    calls = a.tape ++ c.tape ++ e.tape ++ f.tape

variable {sa sb sc : FoldStream.Step} {root h last : Block} {l extra : Tape} {i k : ℕ}
    {hash : QueryStream.Hash}

theorem calls (ok : Recorded hash start reg hist z out n link sa sb sc root extra) :
    extra.length = 7 ∧ log extra ⊆ db ∧ QueryStream.replay hash extra = true := by
  obtain ⟨a,c,e,f,rfl⟩ := ok
  have ha := BarrierBuffer.checked a.step
  have hc := BarrierBuffer.checked c.step
  have he := BarrierBuffer.checked e.step
  have hf := BarrierBuffer.checked f.ok
  refine ⟨?_,?_,?_⟩
  · rw [(BarrierStream.stepped ha.1).1,(BarrierStream.stepped hc.1).1,
      (BarrierStream.stepped he.1).1,(BarrierStream.finished hf.1).1]
    rfl
  · simp only [log,List.map_append,List.append_subset]
    exact ⟨⟨⟨a.sub,c.sub⟩,e.sub⟩,f.sub⟩
  · rw [QueryStream.appended,QueryStream.appended,QueryStream.appended,
      ha.2,hc.2,he.2,hf.2]
    rfl

theorem equations (ok : Recorded hash start reg hist z out n link sa sb sc root extra) :
    DrawReplay.Equations start reg hist z out n link sa sb sc root := by
  obtain ⟨a,c,e,f,_⟩ := ok
  exact ⟨level a,level c,level e,BarrierLevel.last f,BarrierLevel.sent a,
    BarrierLevel.sent c,BarrierLevel.sent e,(BarrierLevel.authenticated f).1⟩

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
        Recorded hash start reg hist z (digest h) i link sa sb sc root extra →
        l.length+i = k ∧
        view body = OpeningWire.encode header ((SuffixReplay.code shape a c e f).encode v) ∧
        QueryFrames.Opening db db src (b.report hist z (digest h) i).initial (digest h) i := by
  obtain ⟨header,tail,v,front,back,link,endpoints⟩ :=
    DrawReplay.checked start reg hist z room sub hp hq hr hs ok
  exact ⟨header,tail,v,front,back,link,fun recd => endpoints (equations recd)⟩

end
end BarrierReplay

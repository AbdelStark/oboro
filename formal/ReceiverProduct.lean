import ReceiverTerminal
import VisitorMiddle
import MixReplay

/-! The two product checks and the point draw of a recorded public opening. -/
namespace ReceiverProduct
open OracleAddress HashDependencies
open JointInputs (History Bytes Request)
open M31Tower (E16)
open FrozenDecoder (Source Reading table)
open TableShape (Assignment geometry)
open CausalEvaluation (Coordinates)
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ReceiverPosition (Record)
open ScheduleDirectory (addresses sequence ids values)
open CanonicalPanels (Anchor sourceIds)
open ReceiptLog (ProductBytes report Received)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

theorem point {h last : Block} {s j : ℕ} {trace : Tape} {z : E16}
    (room : ChallengeReplay.fits trace)
    (sample : FieldStream.sample "sumcheck".toUTF8 "indexed-point".toUTF8 h s ByteArray.empty
      trace = some (FieldStream.store (FieldDraw.encode z),last,j,[])) :
    FieldDraw.consume wire .sumcheck PointGrammar.label (digest h) s [] (ChallengeReplay.log trace) =
      some (z,digest last,j,[]) := by
  have lab : WireOctets.view "indexed-point".toUTF8 = PointGrammar.label := by decide +kernel
  have ok := (ChallengeReplay.round_iff (phase := .sumcheck) (label := "indexed-point".toUTF8)
      (prev := h) (seq := s) (taken := trace) (rest := []) (answer := last) (z := z) (j := j)
      (by rw [List.append_nil]; exact room)).mp (by rw [List.append_nil]; exact sample)
  rw [lab] at ok
  simpa only [List.append_nil] using ok.read []

theorem compact {d : DecodedProjection.Tile} (b : Coordinates d)
    (x : Assignment (geometry b.lo b.hi b.pos) d.positions)
    {height : ℕ} {u : Option (Fin d.positions) → Fin d.ranks → ℕ} {v : ℕ → E16}
    (pad : RankedFactors.Padded (DecodedProjection.model d) height)
    (link : RankedFactors.Linked b x u v height) {total y : E16}
    (check : OpeningReplay.Accepted total (b.factor x b.z) y) :
    OpeningReplay.Accepted total (RankedFactors.last b x u v height) y := by
  have live := RankedFactors.same b pad
  have eq := RankedFactors.live (b.lo++b.hi) b.pos x b.data.slot b.data.rank b.data.sched b.z
    u v height (fun p i h => (live p i h).2) link
  unfold RankedFactors.last
  rw [eq]
  exact check

/-- The suffix always starts at the end of the compared product.
Neither its counter nor its previous digest is chosen separately. -/
def entry {d : DecodedProjection.Tile} (b : Coordinates d) (payload : OpeningWire.Payload)
    (mixLog : History) (u : Address) (h : Block) (trace : Tape) (log : History)
    (a : Address) (w : Digest) (m : ℕ) :=
  b.report (mixLog ++ (u,digest h)::(ChallengeReplay.log trace ++ log) ++ [(a,w)])
    payload.endValue w (m+1)

theorem receive {src : Fin 336 → Source} {anchors : Fin 336 → Anchor}
    {tile : Fin 336} {tape past : History} {reqs : List Request} {pre : Block}
    {bs : List Bytes} {rs : List Record} {cs chunks : List (List Reading)}
    {t : ScheduleTable.Table} {out : ReceiverTerminal.Maps}
    {raw tail : List Bool} {payload : OpeningWire.Payload}
    {log : History} {mix : Tape} {c : Block} {final w : Digest} {s j m : ℕ} {u a : Address}
    {parts : List (List E16)} {trace : Tape} {h last : Block}
    {p q r f : SuffixWire.Plan}
    (proof : ReceiverDirectory.Session (src tile) (anchors tile) tape reqs bs rs cs)
    (start : past ⊆ tape) (head : JointPrefix.check past = some (reqs,digest pre))
    (source : 1 ≤ (src tile).digits ∧ (src tile).digits ≤ 8)
    (jobs : cs.flatten = chunks.flatten)
    (b : Coordinates (table (src tile) chunks.flatten))
    (x : Assignment (geometry b.lo b.hi b.pos) 5114)
    (room : (src tile).rows ≤ 2^(b.lo++b.hi).length)
    (built : ScheduleRemap.collect ScheduleTable.empty (ReceiverSchedules.workers (src tile) chunks) =
      some (t,out))
    (readout : OpeningWire.decode ((src tile).low+(src tile).high+13) raw = some (payload,tail))
    (full : ChallengeReplay.fits mix)
    (mixed : MixStream.check (MixStream.schedule b.lo.length (b.lo++b.hi).length 5114)
      (MixReplay.values x (MixGrammar.order (b.lo++b.hi).length 5114))
      pre 330 mix = some (c,s,[]))
    (space : s+1 < 2^64) (absorbed : u.val = (PointGrammar.message (digest c) s payload.q).wire)
    (ordered : parts.flatten = VisitorMiddle.rowDots b x rs)
    (middle : payload.q 14 = (parts.map List.sum).sum)
    (fits : ChallengeReplay.fits trace)
    (sample : FieldStream.sample "sumcheck".toUTF8 "indexed-point".toUTF8 h (s+1)
      ByteArray.empty trace = some (FieldStream.store (FieldDraw.encode b.z),last,j,[]))
    (events : OpeningWire.Events payload.pairs ((b.lo++b.hi)++b.pos) (digest last) j log final m)
    (limit : m+1 < 2^64)
    (endMsg : a.val = (TerminalGrammar.message final m payload.endValue).wire)
    (equal : OpeningReplay.Accepted
      (OpeningWire.run (OpeningWire.start payload.q b.z) payload.pairs ((b.lo++b.hi)++b.pos))
      (ReceiverTerminal.factor b x t out rs) payload.endValue)
    (suffix : SuffixWire.Body p q r f)
    (read : (SuffixWire.body p q r f).read tail = some suffix) :
    let claim := entry b payload (ChallengeReplay.log mix) u h trace log a w m
    claim.log ⊆ tape →
    (Functional tape → ¬ AuthenticatedGraph.Alias tape →
      LinkedSuffix.Checked tape tape (anchors tile).src (anchors tile).first (anchors tile).root
        claim.initial claim.digest claim.seq suffix) →
    ∃ receipt : Received src (sourceIds anchors) tape tile chunks.flatten raw,
      receipt.bs = bs ∧ receipt.rs = reqs ∧ receipt.panels = cs ∧
      receipt.firstRow = (anchors tile).first ∧ receipt.root = (anchors tile).root ∧
      report receipt.prefixBytes = claim ∧
      raw = OpeningWire.encode payload ((SuffixWire.body p q r f).encode suffix) ∧
      ∀ db : History, Functional tape → ¬ AuthenticatedGraph.Alias tape →
        OrdinaryCalls.Keeps tape db → db ⊆ tape →
          CausalEvaluation.VerifiedTile (sourceIds anchors) (FrozenDecoder.fromBytes src)
            tape db (table (src tile) chunks.flatten) := by
  intro claim members ok
  have streams := (MixReplay.sent b.lo.length (PointGrammar.errors (b.array 0)) x full mixed).1
  have count := proof.count
  rw [jobs] at count
  obtain ⟨mid,link⟩ := VisitorMiddle.products proof source jobs b x room ordered (q := payload.q) middle
  have checked := ReceiverTerminal.checked b x t out proof source jobs built room equal
  have back := compact b x (RankedFactors.frozen (src tile) _ count) link checked
  let d := addresses (sequence (src tile)) chunks
  let prod : ProductBytes (table (src tile) chunks.flatten) (src tile).rows (digest pre) raw :=
    ⟨b,x,payload,tail,readout,ChallengeReplay.log mix,digest c,s,streams,u,digest h,space,absorbed,mid,
      ChallengeReplay.log trace,digest last,j,point fits sample,log,final,m,events,limit,a,w,endMsg,
      ids d,values (b.lo++b.hi) x b.z d.chunks,link,back⟩
  let receipt : Received src (sourceIds anchors) tape tile chunks.flatten raw :=
    ⟨past,start,reqs,digest pre,head,bs,proof.seen,cs,proof.read,jobs,count,prod,members,
      p,q,r,f,suffix,read,(anchors tile).first,(anchors tile).root,ok⟩
  exact ⟨receipt,rfl,rfl,rfl,rfl,rfl,rfl,ReceiptLog.exactBytes receipt,
    fun _ => ReceiptLog.verified receipt⟩

end
end ReceiverProduct

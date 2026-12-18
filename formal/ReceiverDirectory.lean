import ReceiverPanel

/-! A sequence of bounded receiver calls over the checked 160
panels gives both product obligations, for arbitrary ordered
worker subdivisions of their 5,115 positions. -/
namespace ReceiverDirectory
open ReceiverPanel ReceiverPosition VisitorFolds
open JointInputs (Request Bytes History)
open HashDependencies (Digest)
open CanonicalPanels (Recorded Anchor)
open FrozenDecoder (Reading Source ordinal table cohort)
open TableShape (Assignment geometry)
open CausalEvaluation (Coordinates)
open ScheduleDirectory (addresses sequence ids values)
noncomputable section
set_option maxHeartbeats 770000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

inductive Panels (s : Source) (a : Anchor) (db : History) :
    List Request → List Bytes → List Record → Prop where
  | stop : Panels s a db [] [] []
  | next {r b rs reqs bs more} {item : Recorded s a db r b}
      (read : Accepted item rs) (rest : Panels s a db reqs bs more) :
      Panels s a db (r::reqs) (b::bs) (rs++more)

variable {s : Source} {a : Anchor} {db past : History} {digest : Digest}
    {reqs : List Request} {bs : List Bytes} {rs : List Record} {zs : List Reading}
    {cs chunks : List (List Reading)}

theorem append {more : List Record} {rest : List Reading}
    (first : List.Forall₂ (Agrees s) rs zs) (next : List.Forall₂ (Agrees s) more rest) :
    List.Forall₂ (Agrees s) (rs++more) (zs++rest) := by
  induction first with
  | nil => exact next
  | cons h _ ih => exact .cons h ih

theorem decoded (tr : Panels s a db reqs bs rs) :
    ∃ cs : List (List Reading),
      List.Forall₂ (fun r b => Nonempty (Recorded s a db r b)) reqs bs ∧
      List.Forall₂ (fun b ys => cohort s b = some ys) bs cs ∧
      List.Forall₂ (Agrees s) rs cs.flatten := by
  induction tr with
  | stop => exact ⟨[],.nil,.nil,.nil⟩
  | @next r b rs reqs bs more item read _ ih =>
    obtain ⟨cs,observed,data,agree⟩ := ih
    obtain ⟨z,run,same⟩ := ReceiverPanel.accepted read
    exact ⟨z::cs,.cons ⟨item⟩ observed,.cons run data,append same agree⟩

structure Session (s : Source) (a : Anchor) (db : History)
    (reqs : List Request) (bs : List Bytes) (rs : List Record) (cs : List (List Reading)) : Prop where
  history : List.Forall₂ (fun r b => Nonempty (Recorded s a db r b)) reqs bs
  read : List.Forall₂ (fun b ys => cohort s b = some ys) bs cs
  paired : List.Forall₂ (Agrees s) rs cs.flatten
  seen : List.Forall₂ (OrdinaryCalls.Panel db) reqs bs
  frames : bs.length = 160
  count : cs.flatten.length = 5115

theorem session (height : 1024 ≤ s.rows) (width : 4096 ≤ s.k)
    (prefix_ok : JointPrefix.check past = some (reqs,digest))
    (tr : Panels s a db reqs bs rs) :
    ∃ cs, Session s a db reqs bs rs cs := by
  obtain ⟨cs,observed,data,agree⟩ := decoded tr
  obtain ⟨seen,frames,count⟩ := CanonicalPanels.panels height width prefix_ok observed data
  exact ⟨cs,observed,data,agree,seen,frames,count⟩

def atPosition (rs : List Record) (i : Option (Fin 5114)) :=
  rs[ordinal i]?.getD ⟨#[],[]⟩

theorem indexed (pair : List.Forall₂ (Agrees s) rs zs)
    {i : Option (Fin 5114)} {z : Reading} (found : zs[ordinal i]? = some z) :
    Agrees s (atPosition rs i) z := by
  obtain ⟨live,eq⟩ := List.getElem?_eq_some_iff.mp found
  have inside := live.trans_eq pair.length_eq.symm
  rw [← eq,atPosition,List.getElem?_eq_getElem inside,Option.getD_some]
  exact pair.get inside live

theorem extent (pair : List.Forall₂ (Agrees s) rs zs) :
    ∀ z ∈ zs, ∀ g ∈ z.packed.groups, g.mask >>> (s.digits+z.digits-1) = 0 := by
  induction pair with
  | nil => simp
  | cons h _ ih =>
    intro z hz
    rcases List.mem_cons.mp hz with rfl|mem
    · exact h.fits
    · exact ih z mem

theorem supplied (proof : Session s a db reqs bs rs cs) (jobs : cs.flatten = chunks.flatten)
    (point : Coordinates (table s chunks.flatten))
    (x : Assignment (geometry point.lo point.hi point.pos) 5114) :
    RankedRows.Supplied point x (amounts point x (atPosition rs)) := by
  apply VisitorFolds.supplied
  intro i r hit
  rw [← jobs] at hit
  have same := indexed proof.paired hit
  have parsed := RankOffsets.read_all proof.read r (List.mem_iff_getElem?.mpr ⟨_,hit⟩)
  exact ⟨same.ok,same.native,parsed.1⟩

/-- The modeled middle check and linked schedule need no separate
hypothesis about the output of a signed fold or validity of a mask. -/
theorem products (proof : Session s a db reqs bs rs cs) (source : 1 ≤ s.digits ∧ s.digits ≤ 8)
    (jobs : cs.flatten = chunks.flatten)
    (point : Coordinates (table s chunks.flatten))
    (x : Assignment (geometry point.lo point.hi point.pos) 5114)
    (size : s.rows ≤ 2^(point.lo++point.hi).length)
    {parts : List (List M31Tower.E16)} {q : PointGrammar.Words}
    (outputs : parts.flatten.length = 5115)
    (given : ∀ i, parts.flatten[ordinal i]? =
      some (RankedRows.perPosition point x (amounts point x (atPosition rs)) i))
    (checked : q 14 = (parts.map List.sum).sum) :
    let d := addresses (sequence s) chunks
    q 14 = RankedFactors.first point x s.rows ∧
    RankedFactors.Linked point x (ids d) (values (point.lo++point.hi) x point.z d.chunks) s.rows := by
  have count := proof.count
  rw [jobs] at count
  obtain ⟨mid,linked⟩ := RankOffsets.factors proof.read source (extent proof.paired)
    jobs count point x size (supplied proof jobs point x) outputs given
  exact ⟨checked.trans mid,linked⟩

end
end ReceiverDirectory

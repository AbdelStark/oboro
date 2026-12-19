import FoldPayload

/-! Supply the fold transcript using only the seven state digests,
the twelve messages, and the preceding terminal digest and counter. -/
namespace FoldPrefix
open FieldStream (Block Tape)
open FoldStream (Step)
open DrawStream (Draws)
open QueryStream (Hash replay)
section
set_option maxHeartbeats 1650000
set_option maxRecDepth 8192

structure Inputs where
  root : Block
  symbols : Block
  values : List ByteArray

def data (s : Step) : Inputs := ⟨s.root,s.symbols,s.rows.map Prod.fst⟩

variable {hash : Hash} {a b c : Inputs} {root h last : Block} {n f fuel : Nat}
    {sa sb sc : Step} {ds : Draws} {l : Tape}

def build (hash : Hash) (a b c : Inputs) (root : Block) (fuel : Nat) (h : Block) (n : Nat) := do
  let ((sa,xs),v,i,r) ← FoldHash.issue hash 0 a.root a.symbols a.values fuel h n
  let ((sb,ys),w,j,s) ← FoldHash.issue hash 1 b.root b.symbols b.values (fuel-r.length) v i
  let ((sc,zs),x,k,t) ← FoldHash.issue hash 2 c.root c.symbols c.values
    (fuel-r.length-s.length) w j
  let (ts,y,f,u) ← IndexHash.issue hash 3 root (fuel-r.length-s.length-t.length) x k
  return (sa,sb,sc,Draws.mk xs ys zs ts,y,f,r++s++t++u)

theorem level {m : Fin 3} {xs : List Nat} (ok : FoldHash.issue hash m a.root a.symbols
    a.values fuel h n = some ((sa,xs),last,f,l)) :
    data sa = a ∧ l.length ≤ fuel ∧ n+l.length = f ∧ replay hash l = true ∧
    ∀ suffix, FoldInputs.level m h n (l++suffix) = some (sa,xs,last,f,suffix) := by
  obtain ⟨r,s,rows,valid,cap,count,seen,read⟩ := FoldHash.generated ok
  have shape : FoldPayload.Valid sa.rows := by unfold FoldPayload.Valid; rw [rows]; exact valid
  exact ⟨by rw [data,r,s,rows],cap,count,seen,
    fun suffix => FoldPayload.level.mpr ⟨read suffix,shape⟩⟩

theorem consumed (ok : build hash a b c root fuel h n = some (sa,sb,sc,ds,last,f,l)) :
    data sa = a ∧ data sb = b ∧ data sc = c ∧
    l.length ≤ fuel ∧ n+l.length = f ∧ f < 2^64 ∧ replay hash l = true ∧
    FoldInputs.scan h n l = some (sa,sb,sc,root,ds,last,f) := by
  simp only [build,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨⟨s₁,xs⟩,v,i,r⟩,one,⟨⟨s₂,ys⟩,w,j,s⟩,two,⟨⟨s₃,zs⟩,x,k,t⟩,three,
    ⟨ts,y,m,u⟩,four,eq⟩ := ok
  cases eq
  dsimp only at two three four ⊢
  obtain ⟨da,ca,na,ra,xa⟩ := level (a := a) one
  obtain ⟨db,cb,nb,rb,xb⟩ := level (a := b) two
  obtain ⟨dc,cc,nc,rc,xc⟩ := level (a := c) three
  obtain ⟨_,cd,nd,endAt,rd,xd⟩ := IndexHash.generated four
  refine ⟨da,db,dc,by simp only [List.length_append]; omega,
    by simp only [List.length_append]; omega,endAt,?_,?_⟩
  · simp [QueryStream.appended,ra,rb,rc,rd]
  · have final := xd []
    rw [List.append_nil] at final
    simp only [List.append_assoc,FoldInputs.scan,bind,Option.bind_eq_some_iff]
    exact ⟨(_,_,_,_,_),xa _,(_,_,_,_,_),xb _,(_,_,_,_,_),xc _,_,FoldPayload.started final,
      _,final,(),by simp [guard],rfl⟩

private theorem advances {m : Fin 4} {xs : List Nat} {t : Tape}
    (ok : DrawStream.read m root h n l = some (xs,last,f,t)) : n ≤ f := by
  simp only [DrawStream.read,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨_,_,eq⟩ := ok
  cases eq
  exact Nat.le_add_right ..

theorem monotone {m : Fin 3} {xs : List Nat} {t : Tape}
    (ok : FoldInputs.level m h n l = some (sa,xs,last,f,t)) : n ≤ f := by
  have seen := FoldInputs.linked ok
  simp only [DrawStream.level,bind,Option.bind_eq_some_iff] at seen
  obtain ⟨⟨ys,b,i,r⟩,draw,⟨⟩,shape,⟨v,j,u⟩,symbol,⟨w,p,a⟩,weights_,_,rounds_,eq⟩ := seen
  cases eq
  simp [guard] at shape
  have more : FoldHash.read sa.symbols sa.weights sa.rows b i r = some (last,f,t) := by
    simp only [FoldHash.read,CallPair.chain,bind,Option.bind_eq_some_iff]
    exact ⟨_,symbol,_,weights_,rounds_⟩
  have link := FoldHash.agrees (hash := fun _ => h) (sym := sa.symbols) shape.1
    (rfl : sa.rows.map Prod.fst = sa.rows.map Prod.fst)
  exact Nat.le_trans (advances draw) (link.monotone more)

theorem recovered (ok : FoldInputs.scan h n l = some (sa,sb,sc,root,ds,last,f))
    (seen : replay hash l = true) (room : f ≤ n+fuel) :
    build hash (data sa) (data sb) (data sc) root fuel h n = some (sa,sb,sc,ds,last,f,l) := by
  simp only [FoldInputs.scan,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨a',xs,v,i,r⟩,one,⟨b',ys,w,j,s⟩,two,⟨c',zs,x,k,t⟩,three,y,_,
    ⟨ts,z,p,u⟩,four,⟨⟩,done,eq⟩ := ok
  cases eq
  dsimp only at two three four done room ⊢
  cases u with
  | cons => simp [guard] at done
  | nil =>
    have ij : i ≤ j := monotone two
    have jk : j ≤ k := monotone three
    have kf : k ≤ p := advances four
    obtain ⟨oa,va⟩ := FoldPayload.level.mp one
    obtain ⟨ob,vb⟩ := FoldPayload.level.mp two
    obtain ⟨oc,vc⟩ := FoldPayload.level.mp three
    obtain ⟨a,rfl,fa⟩ := FoldHash.recovered (fuel := fuel) oa va seen (by omega)
    obtain ⟨_,_,_,_,ca,na,_,_⟩ := FoldHash.generated fa
    rw [QueryStream.appended,Bool.and_eq_true] at seen
    obtain ⟨b,rfl,fb⟩ := FoldHash.recovered (fuel := fuel-a.length) ob vb seen.2 (by omega)
    obtain ⟨_,_,_,_,cb,nb,_,_⟩ := FoldHash.generated fb
    have seen' := seen.2
    rw [QueryStream.appended,Bool.and_eq_true] at seen'
    obtain ⟨c,rfl,fc⟩ := FoldHash.recovered (fuel := fuel-a.length-b.length) oc vc seen'.2 (by omega)
    obtain ⟨_,_,_,_,cc,nc,_,_⟩ := FoldHash.generated fc
    have seen'' := seen'.2
    rw [QueryStream.appended,Bool.and_eq_true] at seen''
    obtain ⟨d,rfl,fd⟩ := IndexHash.recovered (fuel := fuel-a.length-b.length-c.length)
      four seen''.2 (by omega)
    simp only [build,data,bind,Option.bind_eq_some_iff]
    exact ⟨_,fa,_,fb,_,fc,_,fd,by simp [List.append_assoc]⟩

end
end FoldPrefix

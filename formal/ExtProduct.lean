import M31Tower

/-! The 63 bilinear coordinates used by Ext16M31::dot. The statements are
over field elements. Machine arithmetic and memory layout are separate. -/

namespace ExtProduct
open M31Tower QuadraticAlgebra

private theorem scale (x y k : ℕ) (h : x*y = 1+k*p) :
    (x : Q4) * y = 1 := by
  have p0 : (p : Q4) = 0 := by
    have e : (p : F) = 0 := ZMod.natCast_self p
    have e' : (p : C2) = 0 := by
      simpa only [map_natCast, map_zero] using congrArg (algebraMap F C2) e
    simpa only [map_natCast, map_zero] using congrArg (algebraMap C2 Q4) e'
  rw [← Nat.cast_mul, h, Nat.cast_add, Nat.cast_mul, p0, mul_zero,
    add_zero, Nat.cast_one]

theorem inverses :
    (2 : Q4) * 1073741824 = 1 ∧ (3 : Q4) * 1431655765 = 1 ∧
    (45 : Q4) * 811271600 = 1 :=
  ⟨scale 2 1073741824 1 (by decide), scale 3 1431655765 2 (by decide),
   scale 45 811271600 17 (by decide)⟩

private theorem two_ne : (2 : Q4) ≠ 0 := left_ne_zero_of_mul_eq_one inverses.1
private theorem three_ne : (3 : Q4) ≠ 0 := left_ne_zero_of_mul_eq_one inverses.2.1
private theorem fortyfive_ne : (45 : Q4) ≠ 0 := left_ne_zero_of_mul_eq_one inverses.2.2

-- Three Karatsuba products over the base field.
private def encodeC (x : C2) : Fin 3 → F := ![x.re, x.im, x.re+x.im]
private def decodeC (x : Fin 3 → F) : C2 := ⟨x 0-x 1, x 2-x 0-x 1⟩

private theorem cmul (x y : C2) : decodeC (encodeC x * encodeC y) = x*y := by
  apply QuadraticAlgebra.ext <;> simp [encodeC, decodeC] <;> ring

def encodeQ (x : Q4) : Fin 3 → Fin 3 → F :=
  ![encodeC x.re, encodeC x.im, encodeC (x.re+x.im)]

def decodeQ (v : Fin 3 → Fin 3 → F) : Q4 :=
  let v0 := decodeC (v 0)
  let v1 := decodeC (v 1)
  let v2 := decodeC (v 2)
  ⟨v0 + v1*base, v2-v0-v1⟩

theorem qmul (x y : Q4) : decodeQ (encodeQ x * encodeQ y) = x*y := by
  simp [decodeQ, encodeQ, cmul]
  apply QuadraticAlgebra.ext <;> simp <;> ring

theorem qadd (v w : Fin 3 → Fin 3 → F) : decodeQ (v+w) = decodeQ v + decodeQ w := by
  have h (x y : Fin 3 → F) : decodeC (x+y) = decodeC x + decodeC y := by
    apply QuadraticAlgebra.ext <;> simp [decodeC] <;> ring
  apply QuadraticAlgebra.ext <;> simp [decodeQ, h] <;> ring

private def points (a b c d : Q4) : Fin 7 → Q4 :=
  let e1 := a+c
  let o1 := b+d
  let e2 := a+4*c
  let o2 := 2*(b+4*d)
  ![a, e1+o1, e1-o1, e2+o2, e2-o2, a+(b+(c+d/2)/2)/2, d]

private def values (a b c d e f g : Q4) : Fin 7 → Q4 :=
  let e1 := a+c+e+g
  let o1 := b+d+f
  let e2 := a+4*c+16*e+64*g
  let o2 := 2*b+8*d+32*f
  ![a, e1+o1, e1-o1, e2+o2, e2-o2, a+(b+(c+(d+(e+(f+g/2)/2)/2)/2)/2)/2, g]

set_option maxHeartbeats 850000 in
private theorem products (a b c d e f g h : Q4) :
    points a b c d * points e f g h =
    values (a*e) (a*f+b*e) (a*g+b*f+c*e) (a*h+b*g+c*f+d*e)
           (b*h+c*g+d*f) (c*h+d*g) (d*h) := by
  have := two_ne
  funext i
  fin_cases i <;> simp [values, points] <;> field_simp <;> ring

def interpolate (v : Fin 7 → Q4) : E16 :=
  let even1 := (v 1+v 2)/2 - v 0 - v 6
  let even2 := ((v 3+v 4)/2 - v 0)/2/2 - 16*v 6
  let c4 := (even2-even1) * 1431655765
  let c2 := even1 - c4
  let odd1 := (v 1-v 2)/2
  let odd2 := (v 3-v 4)/2/2
  let residual := 4*(4*(4*(v 5-v 0)-c2)-c4)-v 6
  let c5 := (residual/2 + 4*odd2 - 4*(4*odd1+odd1)) * 811271600
  let c3 := (odd2-odd1)*1431655765 - 4*c5 - c5
  let c1 := odd1-c3-c5
  pack (v 0+u*c4) (c1+u*c5) (c2+u*v 6) c3

set_option maxHeartbeats 2000000 in
private theorem recover (a b c d e f g : Q4) :
    interpolate (values a b c d e f g) = pack (a+u*e) (b+u*f) (c+u*g) d := by
  have ht := two_ne
  have hr := three_ne
  have hf := fortyfive_ne
  let v := values a b c d e f g
  have h1 : (v 1+v 2)/2 - v 0 - v 6 = c+e := by simp [v, values]; field_simp; ring
  have h2 : ((v 3+v 4)/2 - v 0)/2/2 - 16*v 6 = c+4*e := by
    simp [v, values]; field_simp; ring
  have h3 : (c+4*e-(c+e))*1431655765 = e := by
    rw [← inv_eq_of_mul_eq_one_right inverses.2.1]; field_simp; ring
  have h4 : (v 1-v 2)/2 = b+d+f := by simp [v, values]; field_simp; ring
  have h5 : (v 3-v 4)/2/2 = b+4*d+16*f := by simp [v, values]; field_simp; ring
  have h6 : (4*(4*(4*(v 5-v 0)-c)-e)-v 6)/2 = 16*b+4*d+f := by
    simp [v, values]; field_simp; ring
  have h7 : (16*b+4*d+f+4*(b+4*d+16*f)-4*(4*(b+d+f)+(b+d+f)))*811271600 = f := by
    rw [← inv_eq_of_mul_eq_one_right inverses.2.2]; field_simp; ring
  have h8 : (b+4*d+16*f-(b+d+f))*1431655765-4*f-f = d := by
    rw [← inv_eq_of_mul_eq_one_right inverses.2.1]; field_simp; ring
  change interpolate v = _
  dsimp only [interpolate]
  rw [h1, h2, h3, add_sub_cancel_right, h4, h5, h6, h7, h8,
    show b+d+f-d-f = b by ring]
  rfl

abbrev Profile := Fin 7 → Fin 3 → Fin 3 → F

def encode (x : E16) : Profile :=
  fun i => encodeQ (points x.re.re x.im.re x.re.im x.im.im i)
def decode (v : Profile) : E16 := interpolate fun i => decodeQ (v i)

private theorem productPacked (a b c d e f g h : Q4) :
    decode (encode (pack a b c d) * encode (pack e f g h)) = pack a b c d * pack e f g h := by
  let l := points a b c d
  let r := points e f g h
  have q : (fun i => decodeQ ((encode (pack a b c d) * encode (pack e f g h)) i)) =
      l * r := by
    funext i
    exact qmul (l i) (r i)

  unfold decode
  rw [q, M31Tower.mul]
  unfold l r
  rw [products, recover]

private theorem surj (x : E16) : ∃ a b c d, x = pack a b c d :=
  ⟨x.re.re, x.im.re, x.re.im, x.im.im, rfl⟩

theorem product (x y : E16) : decode (encode x * encode y) = x*y := by
  obtain ⟨a,b,c,d,rfl⟩ := surj x
  obtain ⟨e,f,g,h,rfl⟩ := surj y
  exact productPacked a b c d e f g h

set_option maxHeartbeats 1500000 in
private theorem plus (x y : Fin 7 → Q4) :
    interpolate (x+y) = interpolate x + interpolate y := by
  have add (a b c d e f g h : Q4) :
      pack a b c d + pack e f g h = pack (a+e) (b+f) (c+g) (d+h) := rfl
  dsimp only [interpolate, Pi.add_apply]
  rw [add]
  have congrPack {a b c d e f g h : Q4} (ha : a = e) (hb : b = f) (hc : c = g)
      (hd : d = h) : pack a b c d = pack e f g h := by rw [ha, hb, hc, hd]
  apply congrPack <;> ring

private theorem linear (v w : Profile) : decode (v+w) = decode v + decode w := by
  unfold decode
  rw [← plus]
  exact congrArg interpolate (funext fun i => qadd (v i) (w i))

/-- The extra slot in an array of 64 words has no role in the result. -/
theorem dot {I : Type} (s : Finset I) (x y : I → E16) :
    decode (∑ i ∈ s, encode (x i) * encode (y i)) = ∑ i ∈ s, x i * y i := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    have h := linear 0 0
    rw [zero_add] at h
    have hz {A : Type} [AddGroup A] (a : A) (e : a = a+a) : a = 0 :=
      add_left_cancel (e.symm.trans (add_zero _).symm)
    exact hz (decode 0) h
  | @insert a s ne ih =>
    rw [Finset.sum_insert ne, Finset.sum_insert ne, linear, ih, product]

end ExtProduct

#print axioms ExtProduct.dot

package enumdemo;

public class Test {
    public static void main(String[] args) {
        A a = A.A1;
        System.out.println(a);       //返回枚举对象的名称
        System.out.println(a.getA());//返回枚举对象的属性a
        System.out.println(a.getB());//返回枚举对象的属性b
    }
}

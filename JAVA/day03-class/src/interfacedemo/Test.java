package interfacedemo;

public class Test {
    public static void main(String[] args) {
        A a = new B();
        a.method();
        a.method2();//接口中默认方法可以在实现类中重写，用对象调用
        A.method3();//接口中静态方法直接用接口名调用
    }
}

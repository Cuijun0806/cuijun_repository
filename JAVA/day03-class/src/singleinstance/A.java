package singleinstance;
//饿汉式单例模式
public class A {
    private static A a = new A();
    private A(){
    }
    public static A getInstance(){
        return a;
    }
}

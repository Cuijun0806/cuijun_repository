package singleinstance;

public class Test {
    public static void main(String[] args) {
        //饿汉式单例模式
        A a = A.getInstance();
        A a1 = A.getInstance();
        System.out.println(a == a1);
        //懒汉式单例模式
        B b = B.getInstance();
        B b1 = B.getInstance();
        System.out.println(b == b1);
    }
}

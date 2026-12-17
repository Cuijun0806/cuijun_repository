package singleinstance;
//懒汉式单例模式：调用的时候创建对象，初始为空
public class B {
    private static B b;
    private B(){
    }
    public static B getInstance(){
        if(b == null){
            b = new B();
        }
        return b;
    }
}
